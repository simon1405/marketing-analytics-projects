# Downloads the public landing-page experiment used by landing-page-test.ps1.
#
# 294,478 rows, ~15.9 MB. Columns: user_id, timestamp, group, landing_page,
# converted. Udacity e-commerce landing page test, 2-24 Jan 2017.
#
# The file is gitignored on purpose: it is third-party data, it is large, and
# it is reproducible from here. Do not commit it.

[CmdletBinding()]
param(
    [string]$Url = "https://raw.githubusercontent.com/beery4010/Analyze-AB-Test-Results/c5f321de37402c2425d33c72b840af53e9e6990d/ab_data.csv",
    [string]$OutFile = "$PSScriptRoot\..\data\ab_data.csv"
)

$dir = Split-Path $OutFile
if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force $dir | Out-Null }

Write-Host "fetching $Url"
Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -UserAgent "data-fetch" -TimeoutSec 120

$f = Get-Item $OutFile
"{0}  ({1:N0} bytes)" -f $f.FullName, $f.Length

$head = Get-Content $OutFile -TotalCount 1
if ($head -ne "user_id,timestamp,group,landing_page,converted") {
    Write-Warning "unexpected header: $head"
    Write-Warning "the mirror may have changed; check the file before trusting any result"
} else {
    "header OK"
}
