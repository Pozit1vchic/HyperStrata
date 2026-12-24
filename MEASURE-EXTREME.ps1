# Owner-run only. No installation, model download, active-config edits, or automatic winner.
# Close any currently running server first. Requires a successful current native build.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('baseline','prefill','decode')]
    [string]$Scenario,
    [string]$Config = 'D:\PolyStrata-890\terminal\strata-nemochonk-heretic.json',
    [string[]]$Feature = @(),
    [string]$Candidate,
    [switch]$FullQualification,
    [ValidateRange(3,9)][int]$Repeats = 3,
    [ValidateRange(0,2)][int]$PromptVariant = 0
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$Config = (Resolve-Path -LiteralPath $Config).Path
if ($Candidate) { $Candidate = (Resolve-Path -LiteralPath $Candidate).Path }
if ($Scenario -eq 'baseline' -and ($Feature.Count -or $Candidate)) {
    throw 'Baseline scenario compares original config/engine to new engine; no candidate flags.'
}
if ($Candidate -and $Feature.Count) { throw 'Pass either an existing candidate or explicit features, not both.' }
if (-not (Test-Path -LiteralPath (Join-Path $root 'terminal\engine-hyper\BUILD.json'))) {
    throw 'Build this release first. Current installation receipt is missing.'
}
if (-not $env:HYPERSTRATA_PYTHON) {
    $knownPython='D:\PolyStrata-890\terminal\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $knownPython) { $env:HYPERSTRATA_PYTHON=$knownPython }
}
$stamp=(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,8)
$reportDir=Join-Path $root 'extreme-reports'
[void](New-Item -ItemType Directory -Force -Path $reportDir)
$report=Join-Path $reportDir ("hyper-matrix-$Scenario-$stamp.json")
Push-Location $root
try {
    if ($Scenario -ne 'baseline' -and -not $Candidate) {
        if (-not $Feature.Count) {
            if ($Scenario -eq 'prefill') {
                $Feature=@('prefill-compact-scratch','prefill-resident-residual','prefill-residual-stage-loan')
            } else {
                $Feature=@('hsd-batch','verify-rows','hsd-dense-checkpoint','hsd-wide8','hsd-draft-id','hsd-tape','hsd-dense-run')
            }
        }
        $Candidate=Join-Path $reportDir ("candidate-$Scenario-$stamp.json")
        $genArgs=@('perf400-candidate','--config',$Config,'--output',$Candidate)
        foreach ($f in $Feature) { $genArgs+=@('--enable',$f) }
        & .\hyperstrata.cmd @genArgs
        if ($LASTEXITCODE -ne 0) { throw 'Candidate generation rejected; no model started. Read the diagnostic.' }
    }
    $matrixArgs=@('perf-matrix','--config',$Config,'--output',$report,'--full','--repeats',"$Repeats",'--prompt-variant',"$PromptVariant",'--pcie-link-samples')
    if ($Candidate) { $matrixArgs+=@('--candidate-config',$Candidate) }
    if ($Scenario -ne 'baseline' -and -not $FullQualification) {
        $matrixArgs+='--same-binary-control'
        if ($Scenario -eq 'prefill') {
            $matrixArgs+=@('--focus','pp-2048','--focus','pp-8192','--focus','pp-32768')
        } else {
            $matrixArgs+=@('--focus','tg-256','--focus','tg-1024','--focus','tg-2048')
        }
        Write-Host 'Diagnostic only, same binary and focused workload. No performance qualification.'
    } else {
        Write-Host 'Full A/B; actual promotion still requires all native and HTTP qualification gates.'
    }
    Write-Host "Report: $report"
    & .\hyperstrata.cmd @matrixArgs
    $code=$LASTEXITCODE
    if (Test-Path -LiteralPath $report) { Write-Host "Report saved: $report" }
    if ($code -ne 0) { throw "Matrix returned $code. Preserve any JSON/log and send it rather than silently retrying." }
} finally { Pop-Location }
