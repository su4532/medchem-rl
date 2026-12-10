<#
.SYNOPSIS
Build two model-visible observations from a saved potency rollout, offline.
.DESCRIPTION
The default case is episode 23, turn 4 (zero-based) in the checked-in
shaped-100 evaluation. Standard output is JSON with visible and withheld
observations. These are reconstructed inputs for an ablation, not wire captures.
#>
[CmdletBinding()]
param(
    [ValidateRange(0, [int]::MaxValue)]
    [int]$EpisodeIndex = 23,

    [ValidateRange(2, [int]::MaxValue)]
    [int]$TurnIndex = 4
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$evidencePath = Join-Path $PSScriptRoot '../../rl_recovery_resume/operations/eval100-recovery/evaluation-100-remote.json'
$evidence = Get-Content -LiteralPath $evidencePath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($EpisodeIndex -ge $evidence.outputs.Count) {
    throw 'Episode index is outside the saved evaluation.'
}
$trace = $evidence.outputs[$EpisodeIndex].trace
if ($TurnIndex -ge $trace.Count) {
    throw 'Turn index is outside the saved episode.'
}

$beforeAssay = $trace[($TurnIndex - 1)].observation
$assay = $trace[($TurnIndex - 1)].action
$branch = $trace[($TurnIndex - 2)].action
$visible = $trace[$TurnIndex].observation
if ($null -eq $assay -or $null -eq $branch -or
    $assay.action -cne 'assay' -or $branch.action -cne 'branch' -or
    $beforeAssay.stage -cne 'selection' -or $visible.stage -cne 'branch') {
    throw 'Choose a branch decision immediately after an accepted assay with an adjacent accepted branch decision.'
}

$ledger = $visible.assay_history
$latest = $ledger[-1]
$parents = @($beforeAssay.assay_history | Where-Object compound_id -eq $branch.branch_compound_id)
if ($latest.compound_id -ne $assay.compound_id -or $parents.Count -ne 1 -or
    $ledger.Count -ne ($beforeAssay.assay_history.Count + 1) -or
    $visible.measurements_used -ne ($beforeAssay.measurements_used + 1) -or
    $visible.measurements_remaining -ne ($beforeAssay.measurements_remaining - 1) -or
    $visible.measurements_remaining -lt 1 -or @($visible.branch_options).Count -eq 0) {
    throw 'The saved transition must append one assay and leave a legal next move.'
}

$parentMeasurement = $parents[0].measurement
$weakMeasurement = $latest.measurement
if ($parentMeasurement.relation -cne '=' -or $weakMeasurement.relation -cne '=' -or
    $null -eq $parentMeasurement.p_activity -or $null -eq $weakMeasurement.p_activity -or
    ($parentMeasurement.p_activity - $weakMeasurement.p_activity) -lt 1.0) {
    throw 'The new result must be exact and at least tenfold weaker than its exact branch measurement.'
}

$visibleJson = ConvertTo-Json -InputObject $visible -Depth 100 -Compress
$withheld = ConvertFrom-Json -InputObject $visibleJson
$mask = 'Result withheld for this evaluation.'
$withheld.assay_history[-1].measurement = $mask

# Undo the mask on a separate copy. Every other field must match the saved input.
$check = ConvertFrom-Json -InputObject (ConvertTo-Json -InputObject $withheld -Depth 100 -Compress)
if ($check.assay_history[-1].measurement -cne $mask) {
    throw 'The entire latest measurement must be replaced by the mask.'
}
$check.assay_history[-1].measurement = $weakMeasurement
if ((ConvertTo-Json -InputObject $check -Depth 100 -Compress) -cne $visibleJson) {
    throw 'The paired observations differ outside the intended measurement.'
}

ConvertTo-Json -InputObject ([ordered]@{ visible = $visible; withheld = $withheld }) -Depth 100
