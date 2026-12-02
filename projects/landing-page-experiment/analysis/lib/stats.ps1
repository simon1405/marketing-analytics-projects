# =============================================================================
#  stats.ps1 -- distribution functions and A/B test primitives
#
#  Dot-source it:  . "$PSScriptRoot\lib\stats.ps1"
#
#  Windows PowerShell 5.1 has no statistical library and this machine has
#  neither Python nor R, so these are implemented directly. Accuracy is well
#  inside what an experiment readout needs; the notes on each say how far.
# =============================================================================

# Complementary error function. Numerical Recipes rational approximation,
# fractional error < 1.2e-7 -- four more digits than any p-value needs.
function Get-Erfc {
    param([Parameter(Mandatory)][double]$X)
    $z = [Math]::Abs($X); $t = 1.0 / (1.0 + 0.5 * $z)
    $ans = $t * [Math]::Exp(-$z*$z - 1.26551223 + $t*(1.00002368 + $t*(0.37409196 + `
        $t*(0.09678418 + $t*(-0.18628806 + $t*(0.27886807 + $t*(-1.13520398 + `
        $t*(1.48851587 + $t*(-0.82215223 + $t*0.17087277)))))))))
    if ($X -ge 0) { $ans } else { 2.0 - $ans }
}

# Standard normal CDF.
function Get-Phi {
    param([Parameter(Mandatory)][double]$Z)
    0.5 * (Get-Erfc (-$Z / [Math]::Sqrt(2.0)))
}

# Inverse standard normal CDF. Acklam's algorithm, relative error ~1.15e-9.
function Get-ZInv {
    param([Parameter(Mandatory)][double]$P)
    if ($P -le 0 -or $P -ge 1) { throw "Get-ZInv: P must be strictly between 0 and 1 (got $P)" }
    $a=@(-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00)
    $b=@(-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,6.680131188771972e+01,-1.328068155288572e+01)
    $c=@(-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,-2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00)
    $d=@(7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,3.754408661907416e+00)
    $pl = 0.02425
    if ($P -lt $pl) {
        $q=[Math]::Sqrt(-2*[Math]::Log($P))
        ((((($c[0]*$q+$c[1])*$q+$c[2])*$q+$c[3])*$q+$c[4])*$q+$c[5]) / (((($d[0]*$q+$d[1])*$q+$d[2])*$q+$d[3])*$q+1)
    } elseif ($P -le 1-$pl) {
        $q=$P-0.5; $r=$q*$q
        ((((($a[0]*$r+$a[1])*$r+$a[2])*$r+$a[3])*$r+$a[4])*$r+$a[5])*$q / ((((($b[0]*$r+$b[1])*$r+$b[2])*$r+$b[3])*$r+$b[4])*$r+1)
    } else {
        $q=[Math]::Sqrt(-2*[Math]::Log(1-$P))
        -((((($c[0]*$q+$c[1])*$q+$c[2])*$q+$c[3])*$q+$c[4])*$q+$c[5]) / (((($d[0]*$q+$d[1])*$q+$d[2])*$q+$d[3])*$q+1)
    }
}

function Get-LogGamma {
    param([Parameter(Mandatory)][double]$X)
    $cof=@(76.18009172947146,-86.50532032941677,24.01409824083091,-1.231739572450155,0.1208650973866179e-2,-0.5395239384953e-5)
    $y=$X; $tmp=$X+5.5; $tmp-=($X+0.5)*[Math]::Log($tmp); $ser=1.000000000190015
    for ($j=0; $j -le 5; $j++) { $y+=1; $ser+=$cof[$j]/$y }
    -$tmp + [Math]::Log(2.5066282746310005*$ser/$X)
}

# Regularised upper incomplete gamma Q(a,x). Series below a+1, continued
# fraction above -- the standard split, each converging fast in its own region.
function Get-GammQ {
    param([Parameter(Mandatory)][double]$A, [Parameter(Mandatory)][double]$X)
    if ($X -lt 0 -or $A -le 0) { throw "Get-GammQ: need A > 0 and X >= 0" }
    if ($X -eq 0) { return 1.0 }
    if ($X -lt $A + 1.0) {
        $ap=$A; $s=1.0/$A; $del=$s
        for ($i=0; $i -lt 1000; $i++) {
            $ap+=1.0; $del*=$X/$ap; $s+=$del
            if ([Math]::Abs($del) -lt [Math]::Abs($s)*1e-16) { break }
        }
        return 1.0 - $s*[Math]::Exp(-$X + $A*[Math]::Log($X) - (Get-LogGamma $A))
    }
    $bb=$X+1.0-$A; $cc=1e300; $dd=1.0/$bb; $h=$dd
    for ($i=1; $i -lt 1000; $i++) {
        $an = -$i*($i-$A); $bb+=2.0
        $dd=$an*$dd+$bb; if ([Math]::Abs($dd) -lt 1e-300) { $dd=1e-300 }
        $cc=$bb+$an/$cc;  if ([Math]::Abs($cc) -lt 1e-300) { $cc=1e-300 }
        $dd=1.0/$dd; $de=$dd*$cc; $h*=$de
        if ([Math]::Abs($de-1.0) -lt 1e-16) { break }
    }
    $h*[Math]::Exp(-$X + $A*[Math]::Log($X) - (Get-LogGamma $A))
}

# Chi-square survival function, P(X > x).
function Get-Chi2Sf {
    param([Parameter(Mandatory)][double]$X, [Parameter(Mandatory)][double]$Df)
    Get-GammQ ($Df/2.0) ($X/2.0)
}

# Sidak-corrected two-sided critical value for K independent comparisons.
# Exact under independence (each variant against its own control users);
# conservative when the comparisons share a control arm.
function Get-SidakZ {
    param([double]$Alpha = 0.05, [int]$K = 1)
    if ($K -lt 1) { $K = 1 }
    $adj = 1 - [Math]::Pow(1-$Alpha, 1.0/$K)
    [pscustomobject]@{ AlphaAdjusted=$adj; ZCritical=(Get-ZInv (1-$adj/2)) }
}

# -----------------------------------------------------------------------------
#  Two-proportion test. Returns rates, pooled z-test, delta-method interval on
#  the rate ratio, and the observed MDE.
#
#  Proportions use z, never t: the variance of a rate is fixed by p itself, so
#  there is no separately estimated variance for a t correction to account for.
# -----------------------------------------------------------------------------
function Test-Proportion {
    param(
        [Parameter(Mandatory)][int]$ControlN,     [Parameter(Mandatory)][int]$ControlX,
        [Parameter(Mandatory)][int]$TreatmentN,   [Parameter(Mandatory)][int]$TreatmentX,
        [double]$ZCritical = 1.959963985, [double]$Power = 0.80
    )
    $p0=$ControlX/$ControlN; $p1=$TreatmentX/$TreatmentN
    $pp=($ControlX+$TreatmentX)/($ControlN+$TreatmentN)
    $sePool=[Math]::Sqrt($pp*(1-$pp)*(1.0/$ControlN+1.0/$TreatmentN))
    $z=($p1-$p0)/$sePool
    $seLog=[Math]::Sqrt((1-$p1)/($TreatmentN*$p1)+(1-$p0)/($ControlN*$p0))
    $ratio=$p1/$p0
    $seDiff=[Math]::Sqrt($p1*(1-$p1)/$TreatmentN+$p0*(1-$p0)/$ControlN)
    [pscustomobject]@{
        ControlRate   = $p0
        TreatmentRate = $p1
        AbsDiff       = $p1-$p0
        AbsLow        = ($p1-$p0)-$ZCritical*$seDiff
        AbsHigh       = ($p1-$p0)+$ZCritical*$seDiff
        RelLift       = $ratio-1
        RelLow        = [Math]::Exp([Math]::Log($ratio)-$ZCritical*$seLog)-1
        RelHigh       = [Math]::Exp([Math]::Log($ratio)+$ZCritical*$seLog)-1
        Z             = $z
        PValue        = 2*(1-(Get-Phi ([Math]::Abs($z))))
        ObservedMDE   = ($ZCritical+(Get-ZInv $Power))*$seDiff/$p0
    }
}

# Users needed PER ARM to detect a relative lift of TargetMDE at the given power.
function Get-RequiredN {
    param(
        [Parameter(Mandatory)][double]$BaselineRate,
        [Parameter(Mandatory)][double]$TargetMDE,
        [double]$ZCritical = 1.959963985, [double]$Power = 0.80
    )
    $delta=$TargetMDE*$BaselineRate
    2*[Math]::Pow($ZCritical+(Get-ZInv $Power),2)*$BaselineRate*(1-$BaselineRate)/($delta*$delta)
}

# -----------------------------------------------------------------------------
#  Omnibus chi-square across k arms, and the sample-ratio check.
#
#  For a 2 x k table the double sum over both cells of each column collapses:
#      (O-E)^2/E + (O-E)^2/(n-E)  ==  (O-E)^2 / ( n * p * (1-p) )
#  The form below is that identity, not a shortcut that drops a cell.
#
#  Arms: objects with .N and .X.
# -----------------------------------------------------------------------------
function Test-Omnibus {
    param([Parameter(Mandatory)][object[]]$Arms)
    $tn=($Arms|Measure-Object N -Sum).Sum
    $tx=($Arms|Measure-Object X -Sum).Sum
    $p=$tx/$tn
    if ($p -le 0 -or $p -ge 1) { return $null }
    $chi=0.0
    foreach ($a in $Arms) { $chi += [Math]::Pow($a.X-$a.N*$p,2)/($a.N*$p*(1-$p)) }
    $df=$Arms.Count-1
    [pscustomobject]@{ PooledRate=$p; ChiSquare=$chi; Df=$df; PValue=(Get-Chi2Sf $chi $df) }
}

# Observed arm sizes against their configured shares. ExpectedShares must come
# from OUTSIDE the data -- deriving them from observed counts makes the test
# circular and it will never fail.
function Test-SampleRatio {
    param(
        [Parameter(Mandatory)][double[]]$ObservedN,
        [Parameter(Mandatory)][double[]]$ExpectedShares
    )
    if ($ObservedN.Count -ne $ExpectedShares.Count) { throw "Test-SampleRatio: length mismatch" }
    $total=($ObservedN|Measure-Object -Sum).Sum
    $shareSum=($ExpectedShares|Measure-Object -Sum).Sum
    $chi=0.0
    for ($i=0; $i -lt $ObservedN.Count; $i++) {
        $e=$total*($ExpectedShares[$i]/$shareSum)
        $chi += [Math]::Pow($ObservedN[$i]-$e,2)/$e
    }
    $df=$ObservedN.Count-1
    $p=Get-Chi2Sf $chi $df
    [pscustomobject]@{
        ChiSquare=$chi; Df=$df; PValue=$p
        # 0.001, not 0.05: this runs on every experiment on every refresh, and
        # a 5% threshold would cry wolf constantly.
        Verdict=$(if($p -lt 0.001){"FAIL"}elseif($p -lt 0.01){"WATCH"}else{"OK"})
    }
}
