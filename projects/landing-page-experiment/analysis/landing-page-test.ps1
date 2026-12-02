# =============================================================================
#  landing-page-test.ps1 -- worked example on a public two-arm experiment
#
#  Run analysis/fetch-data.ps1 first.
#
#  Demonstrates the full readout order used throughout this repo:
#      data quality  ->  sample ratio  ->  test  ->  power
#  in that sequence, because each step can invalidate the ones after it.
#
#  Output feeds dashboards/landing-page-readout.html.
# =============================================================================

[CmdletBinding()]
param(
    [string]$Csv        = "$PSScriptRoot\..\data\ab_data.csv",
    [string]$ResultJson = "$PSScriptRoot\..\data\results.json",
    [double]$Alpha      = 0.05
)

. "$PSScriptRoot\lib\stats.ps1"

if (-not (Test-Path $Csv)) { throw "missing $Csv -- run fetch-data.ps1 first" }

$ALIGNED = @('control|old_page','treatment|new_page')

# ---- pass 1: cross-tab, duplicate detection, date range ----------------------
$cross=@{}; $seen=@{}; $dupUsers=@{}; $minTs=$null; $maxTs=$null; $rows=0

$sr=New-Object System.IO.StreamReader($Csv)
[void]$sr.ReadLine()
while($null -ne ($line=$sr.ReadLine())){
    if($line.Length -lt 5){continue}
    $p=$line.Split(','); $uid=$p[0]; $ts=$p[1]; $grp=$p[2]; $lp=$p[3]; $conv=[int]$p[4]
    $rows++
    $k="$grp|$lp"
    if(-not $cross.ContainsKey($k)){ $cross[$k]=@{n=0;c=0} }
    $cross[$k].n++; $cross[$k].c+=$conv
    if($seen.ContainsKey($uid)){ $dupUsers[$uid]=1 } else { $seen[$uid]=$grp }
    if($null -eq $minTs -or $ts -lt $minTs){$minTs=$ts}
    if($null -eq $maxTs -or $ts -gt $maxTs){$maxTs=$ts}
}
$sr.Close()

"=== RAW FILE ==="
"  rows           : {0:N0}" -f $rows
"  unique user_id : {0:N0}" -f $seen.Count
"  date range     : {0} .. {1}" -f $minTs.Substring(0,10),$maxTs.Substring(0,10)

"`n=== DATA QUALITY: group x landing_page ==="
$mis=0
foreach($k in ($cross.Keys|Sort-Object)){
    $ok = $ALIGNED -contains $k
    if(-not $ok){ $mis += $cross[$k].n }
    "  {0,-26} n={1,7:N0}  conv={2,6:N0}  rate={3,7:P3}  [{4}]" -f `
        $k,$cross[$k].n,$cross[$k].c,($cross[$k].c/$cross[$k].n),$(if($ok){"aligned"}else{"MISROUTED"})
}
"  misrouted rows: {0:N0} ({1:P2} of file)" -f $mis,($mis/$rows)

# ---- pass 2: drop misrouted rows and every row of any repeated user ----------
# Exclude repeated IDs consistently before comparing the arms.
$arm=@{ control=@{n=0;c=0}; treatment=@{n=0;c=0} }
$droppedDup=0; $droppedMis=0
$sr=New-Object System.IO.StreamReader($Csv)
[void]$sr.ReadLine()
while($null -ne ($line=$sr.ReadLine())){
    if($line.Length -lt 5){continue}
    $p=$line.Split(','); $uid=$p[0]; $grp=$p[2]; $lp=$p[3]; $conv=[int]$p[4]
    if($ALIGNED -notcontains "$grp|$lp"){ $droppedMis++; continue }
    if($dupUsers.ContainsKey($uid)){ $droppedDup++; continue }
    $arm[$grp].n++; $arm[$grp].c+=$conv
}
$sr.Close()

$n0=$arm.control.n; $x0=$arm.control.c
$n1=$arm.treatment.n; $x1=$arm.treatment.c

"`n=== AFTER CLEANING ==="
"  dropped misrouted rows        : {0:N0}" -f $droppedMis
"  dropped rows of repeated users: {0:N0} ({1:N0} distinct users)" -f $droppedDup,$dupUsers.Count
"  analysis set                  : {0:N0} users" -f ($n0+$n1)
"  control   n={0,7:N0}  conv={1,6:N0}  rate={2,8:P4}" -f $n0,$x0,($x0/$n0)
"  treatment n={0,7:N0}  conv={1,6:N0}  rate={2,8:P4}" -f $n1,$x1,($x1/$n1)

# ---- sample ratio -------------------------------------------------------------
# 50/50 is the CONFIGURED split for this experiment, supplied here rather than
# derived from the counts being tested.
$srm = Test-SampleRatio -ObservedN @($n0,$n1) -ExpectedShares @(0.5,0.5)
"`n=== SAMPLE RATIO (expected 50/50) ==="
"  observed : {0:P3} / {1:P3}" -f ($n0/($n0+$n1)),($n1/($n0+$n1))
"  chi2={0:N4}  df={1}  p={2:N4}  -> {3}" -f $srm.ChiSquare,$srm.Df,$srm.PValue,$srm.Verdict
if ($srm.Verdict -eq "FAIL") { Write-Warning "sample ratio mismatch -- everything below is untrustworthy" }

# ---- the test -----------------------------------------------------------------
$zc = (Get-SidakZ -Alpha $Alpha -K 1).ZCritical    # one comparison, so no correction
$t  = Test-Proportion -ControlN $n0 -ControlX $x0 -TreatmentN $n1 -TreatmentX $x1 -ZCritical $zc

"`n=== TEST: new_page vs old_page ==="
"  control   : {0:P4}" -f $t.ControlRate
"  treatment : {0:P4}" -f $t.TreatmentRate
"  abs diff  : {0:P4}  {3:P0} CI [{1:P4}, {2:P4}]" -f $t.AbsDiff,$t.AbsLow,$t.AbsHigh,(1-$Alpha)
"  rel lift  : {0:P2}  {3:P0} CI [{1:P2}, {2:P2}]" -f $t.RelLift,$t.RelLow,$t.RelHigh,(1-$Alpha)
"  z={0:N4}  p={1:N4}  -> {2}" -f $t.Z,$t.PValue,$(if($t.PValue -lt $Alpha){"SIGNIFICANT"}else{"not significant"})

"`n=== POWER ==="
"  observed MDE (80% power): {0:P2} relative" -f $t.ObservedMDE
foreach($target in 0.01,0.02,0.05){
    $need = Get-RequiredN -BaselineRate $t.ControlRate -TargetMDE $target -ZCritical $zc
    "  {0,4:P0} MDE -> {1,12:N0}/arm   have {2:N0} ({3:N2}x)" -f $target,$need,$n0,($n0/$need)
}

$verdict = if ($srm.Verdict -eq "FAIL") { "INVALID - sample ratio mismatch" }
    elseif ($t.RelLow -gt 0) { "WIN" }
    elseif ($t.RelHigh -lt 0) { "LOSS" }
    elseif ($t.ObservedMDE -gt 0.05) { "UNDERPOWERED - could only detect {0:P1}" -f $t.ObservedMDE }
    else { "INCONCLUSIVE - interval includes zero; retain the existing page" }
"`n=== VERDICT ===`n  $verdict"

[ordered]@{
    rows=$rows; uniqueUsers=$seen.Count
    dateMin=$minTs.Substring(0,10); dateMax=$maxTs.Substring(0,10)
    misroutedRows=$mis; duplicateUsers=$dupUsers.Count; droppedDupRows=$droppedDup
    controlN=$n0; controlX=$x0; treatmentN=$n1; treatmentX=$x1
    srm=$srm; test=$t; verdict=$verdict
    crossTab=($cross.Keys|Sort-Object|ForEach-Object{ @{cell=$_;n=$cross[$_].n;conv=$cross[$_].c} })
} | ConvertTo-Json -Depth 6 | Out-File $ResultJson -Encoding utf8
"`nwrote $ResultJson"
