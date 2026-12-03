# One-time move of persona-data into this project layout.
# Run from the persona-study folder in the VS Code terminal:
#   powershell -ExecutionPolicy Bypass -File .\reorganize.ps1 -DryRun   # preview, moves nothing
#   powershell -ExecutionPolicy Bypass -File .\reorganize.ps1           # do it
# Only moves files (same drive, so it's instant). Deletes nothing except
# the persona-data folder at the end, and only if it is empty.
param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$old  = Join-Path (Split-Path $here) "persona-data"
$cout = Join-Path (Split-Path $here) "Claude outputs"

function Move-One($src, $dst) {
    if (-not (Test-Path -LiteralPath $src)) { Write-Host "skip (not found): $src"; return }
    if (Test-Path -LiteralPath $dst) { Write-Host "skip (already exists): $dst"; return }
    Write-Host "move $src`n  -> $dst"
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
        Move-Item -LiteralPath $src -Destination $dst
    }
}

$sets = @{ "All_Beauty" = "all_beauty"; "Beauty_and_Personal_Care" = "beauty_and_personal_care" }

foreach ($cat in $sets.Keys) {
    $ds  = $sets[$cat]
    $out = Join-Path $old "out_$cat"
    # downloads -> data\raw
    Move-One (Join-Path $old "$cat.jsonl.gz")      (Join-Path $here "data\raw\$cat.jsonl.gz")
    Move-One (Join-Path $old "meta_$cat.jsonl.gz") (Join-Path $here "data\raw\meta_$cat.jsonl.gz")
    # scratch database -> data\interim
    Move-One (Join-Path $out "work.sqlite")        (Join-Path $here "data\interim\$ds.sqlite")
    # earlier k-means results -> results\<dataset>
    Move-One (Join-Path $out "kmeans_tfidf")       (Join-Path $here "results\$ds\kmeans_tfidf")
    # tables, samples, profile -> data\processed\<dataset>
    if (Test-Path -LiteralPath $out) {
        Get-ChildItem -LiteralPath $out | Where-Object { $_.Name -notin @("work.sqlite", "kmeans_tfidf") } | ForEach-Object {
            Move-One $_.FullName (Join-Path $here "data\processed\$ds\$($_.Name)")
        }
    }
    Move-One (Join-Path $old "run_$cat.log")       (Join-Path $here "data\processed\$ds\build.log")
}

# old script copies (updated versions are in src\) and superseded scripts -> _archive
Move-One (Join-Path $old "build_tables.py")     (Join-Path $here "_archive\build_tables_old.py")
Move-One (Join-Path $old "kmeans_baseline.py")  (Join-Path $here "_archive\kmeans_baseline_old.py")
Move-One (Join-Path $cout "build_customers.py") (Join-Path $here "_archive\build_customers.py")
Move-One (Join-Path $cout "build_histories.py") (Join-Path $here "_archive\build_histories.py")

# remove persona-data only if nothing is left in it
if (-not $DryRun -and (Test-Path -LiteralPath $old)) {
    Get-ChildItem -LiteralPath $old -Directory -Recurse | Sort-Object FullName -Descending |
        Where-Object { -not (Get-ChildItem -LiteralPath $_.FullName -Force) } |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName }
    if (-not (Get-ChildItem -LiteralPath $old -Force)) { Remove-Item -LiteralPath $old; Write-Host "removed empty persona-data" }
    else { Write-Host "persona-data still has files; left it alone:"; Get-ChildItem -LiteralPath $old -Recurse | Select-Object -ExpandProperty FullName }
}
if ($DryRun) { Write-Host "`nDry run only. Nothing moved." } else { Write-Host "`nDone." }
