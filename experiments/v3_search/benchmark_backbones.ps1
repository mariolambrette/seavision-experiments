<#
.SYNOPSIS
    WP26 unattended: four backbones on one GPU, one command after another.

.DESCRIPTION
    "One backbone per command, never a loop" was made because loops that
    carried on hid two crashes (WP9). This queue does carry on to the next
    backbone (Mario, 18 December 2026), so it is built so that a failure
    cannot be hidden:

      - Nothing counts as done until its passed manifest is on disk
        (search_manifest.json; text_step_manifest.json for a text backbone).
        Never an exit code alone, never this script's memory.
      - Every failed attempt is said in red, and kept in failures_gpu<n>.txt,
        which this script only ever adds to. One that a retry put right is
        reported at the end too.
      - The last thing it says is the state of its four backbones, read back
        from disk. It exits 0 only if all four are done.
      - -Status says the same for all eight at any time, and whether each
        queue is running and when each backbone last wrote a record.
      - WP27's choice refuses until all eight are done, whatever this says.

    Per backbone: run.py --step1, --step2, --search and, for a text backbone,
    --text, each only after the one before. A command that fails is run again
    (the same command resumes), 5 attempts in all, a minute apart; then the
    rest of that backbone is left and the next one starts. One whose manifest
    checks failed is not run again: it is to be examined.

    Started again by the same line, it passes over what is done and goes on
    with the rest. Nothing may be committed or changed in this clone while it
    runs: run.py refuses uncommitted changes and a second commit.

    Writes only to v3_search_queue, beside run.yaml's `out`: gpu<n>.log
    (everything the commands print) and failures_gpu<n>.txt.

.EXAMPLE
    .\experiments\v3_search\benchmark_backbones.ps1 -Gpu 0
    .\experiments\v3_search\benchmark_backbones.ps1 -Gpu 1
    .\experiments\v3_search\benchmark_backbones.ps1 -Status
#>
[CmdletBinding(DefaultParameterSetName = 'Queue')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'Queue')]
    [ValidateSet(0, 1)] [int] $Gpu,
    [Parameter(Mandatory = $true, ParameterSetName = 'Status')]
    [switch] $Status,
    [Parameter(ParameterSetName = 'Queue')]
    [int] $WaitSeconds = 60
)
$ErrorActionPreference = 'Stop'

# WP24's division: each GPU one of the two largest, then the rest.
$Queues = @{
    0 = @('bioclip25_huge', 'clip_laion2b', 'bioclip2', 'bio_dino_252')
    1 = @('dinov3_vith16plus', 'siglip2_naflex', 'dinov3_vitl16',
          'dinov2_vitl14_reg')
}
$TextBackbones = @('clip_laion2b', 'bioclip2', 'bioclip25_huge',
                   'siglip2_naflex')
$Attempts = 5

$Root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$Runner = Join-Path $PSScriptRoot 'run.py'

function Get-RunPath([string] $key) {
    $m = @(Select-String -LiteralPath (Join-Path $PSScriptRoot 'run.yaml') `
           -Pattern "^${key}:\s*(\S+)")
    if ($m.Count -ne 1) { throw "run.yaml: no single '$key'" }
    $m[0].Matches[0].Groups[1].Value
}
$Out = Get-RunPath 'out'
$OutText = Get-RunPath 'out_text'
$Notes = Join-Path (Split-Path $Out -Parent) 'v3_search_queue'

# ------------------------------------------------- what is on disk
function Get-Manifest([string] $backbone, [string] $step) {
    if ($step -eq 'text') {
        $stem = Join-Path (Join-Path $OutText $backbone) 'text_step_manifest'
    } else {
        $stem = Join-Path (Join-Path $Out $backbone) 'search_manifest'
    }
    @{ passed = "$stem.json"; failed = "$stem.failed.json" }
}

function Test-Failed([string] $backbone) {
    foreach ($step in @(Get-Closing $backbone)) {
        $m = Get-Manifest $backbone $step
        if (Test-Path -LiteralPath $m.failed) { return $true }
    }
    $false
}

function Test-Closed([string] $backbone, [string] $step) {
    $m = Get-Manifest $backbone $step
    (Test-Path -LiteralPath $m.passed) -and
        -not (Test-Path -LiteralPath $m.failed)
}

function Get-Closing([string] $backbone) {
    'search'
    if ($TextBackbones -contains $backbone) { 'text' }
}

function Get-Records([string] $folder) {
    Get-ChildItem -LiteralPath $folder -Filter '*.json' `
        -ErrorAction SilentlyContinue
}

function Get-State([string] $backbone) {
    # 'done', or what is missing: from the files alone
    foreach ($step in @(Get-Closing $backbone)) {
        $m = Get-Manifest $backbone $step
        if (Test-Path -LiteralPath $m.failed) {
            return "its $step CHECKS FAILED: examine $($m.failed)"
        }
        if (-not (Test-Path -LiteralPath $m.passed)) {
            $base = $Out
            if ($step -eq 'text') { $base = $OutText }
            $at = Join-Path $base $backbone
            $recs = @(Get-Records (Join-Path $at 'trials'))
            if ($recs.Count -eq 0) { return "its $step has no record yet" }
            $all = $recs + @(Get-Records (Join-Path $at 'reruns'))
            $last = @($all | Sort-Object LastWriteTime)[-1].LastWriteTime
            $ago = [int] [math]::Floor(((Get-Date) - $last).TotalMinutes)
            return "its $step is not finished: $($recs.Count) records, " +
                   "last heard of $ago min ago"
        }
    }
    'done'
}

function Show-States([string[]] $backbones) {
    # one line each; $Left: how many are not done
    $left = 0
    foreach ($b in $backbones) {
        $s = Get-State $b
        if ($s -eq 'done') {
            Say ("  DONE      {0}" -f $b) 'Green'
        } else {
            $left++
            Say ("  NOT DONE  {0}: {1}" -f $b, $s) 'Red'
        }
    }
    $script:Left = $left
}

# ------------------------------------------------- saying and keeping
$Log = $null
function Say([string] $text, [string] $colour = '') {
    if ($colour) { Write-Host $text -ForegroundColor $colour }
    else { Write-Host $text }
    if ($null -ne $script:Log) { $script:Log.WriteLine($text) }
}

$Failures = New-Object System.Collections.Generic.List[string]
function Add-Failure([string] $text) {
    $line = "{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $text
    $script:Failures.Add($line)
    Say "FAILED  $line" 'Red'
    $script:Kept.WriteLine($line)
}

function Open-Text([string] $path) {
    $w = New-Object System.IO.StreamWriter($path, $true)
    $w.AutoFlush = $true
    $w
}

function Open-Lock([int] $n) {
    # held for as long as a queue runs; released by Windows if it dies
    [System.IO.File]::Open((Join-Path $Notes "gpu$n.lock"), 'OpenOrCreate',
                           'ReadWrite', 'None')
}

# ------------------------------------------------- -Status
if ($Status) {
    $total = 0
    foreach ($n in 0, 1) {
        $running = $false
        if (Test-Path -LiteralPath (Join-Path $Notes "gpu$n.lock")) {
            try { (Open-Lock $n).Dispose() } catch { $running = $true }
        }
        if ($running) { Say "GPU ${n}: queue running" 'Green' }
        else { Say "GPU ${n}: queue NOT running" 'Yellow' }
        Show-States $Queues[$n]
        $total += $script:Left
        $kept = Join-Path $Notes "failures_gpu$n.txt"
        if (Test-Path -LiteralPath $kept) {
            Say '  every failed attempt so far, put right or not:'
            foreach ($line in @(Get-Content -LiteralPath $kept)) {
                Say "    $line" 'Yellow'
            }
        }
    }
    if ($total -gt 0) {
        Say "$total of 8 backbones NOT DONE" 'Red'
        exit 1
    }
    Say 'all 8 backbones done' 'Green'
    exit 0
}

# ------------------------------------------------- one command
function Invoke-Run([string] $backbone, [string] $step) {
    # -> its exit code; a command that never started is a failure too
    $global:LASTEXITCODE = -1
    $ErrorActionPreference = 'Continue'      # stderr is text, not an error
    try {
        & python -u $Runner --backbone $backbone "--$step" `
            --device "cuda:$Gpu" 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                Say $_.Exception.Message
            } else { Say "$_" }
        }
        $global:LASTEXITCODE
    } catch {
        Say "the command did not start: $($_.Exception.Message)"
        -1
    }
}

function Invoke-Step([string] $backbone, [string] $step) {
    # -> whether the step is done, after at most $Attempts attempts
    $closes = @(Get-Closing $backbone) -contains $step
    for ($n = 1; $n -le $Attempts; $n++) {
        Say ("`n=== {0:yyyy-MM-dd HH:mm:ss}  {1} --{2}, attempt {3} of {4}" `
             -f (Get-Date), $backbone, $step, $n, $Attempts) 'Cyan'
        $code = Invoke-Run $backbone $step
        $closed = $closes -and (Test-Closed $backbone $step)
        if ($code -eq 0 -and ($closed -or -not $closes)) { return $true }
        $what = "$backbone --$step, attempt ${n}: "
        if ($code -ne 0) { Add-Failure ($what + "exit code $code") }
        else { Add-Failure ($what + 'ended cleanly but left no passed manifest') }
        if ($closed) { return $true }        # the disk decides
        if (Test-Failed $backbone) {
            Say 'its checks failed: not run again'
            return $false
        }
        if ($n -lt $Attempts) { Start-Sleep -Seconds $WaitSeconds }
    }
    $false
}

# ------------------------------------------------- the queue
$changes = @(git -C $Root status --porcelain)
if ($LASTEXITCODE -ne 0) {
    Write-Host "refusing to start: git gave no status for $Root" `
        -ForegroundColor Red
    exit 1
}
if ($changes.Count -gt 0) {
    Write-Host "refusing to start: uncommitted changes in $Root" `
        -ForegroundColor Red
    exit 1
}
New-Item -ItemType Directory -Force -Path $Notes | Out-Null
try { $lock = Open-Lock $Gpu } catch {
    Write-Host "refusing to start: a queue is already running on GPU $Gpu" `
        -ForegroundColor Red
    exit 1
}
$mine = $Queues[$Gpu]
$ended = $false
try {
    $Log = Open-Text (Join-Path $Notes "gpu$Gpu.log")
    $Kept = Open-Text (Join-Path $Notes "failures_gpu$Gpu.txt")
    Say ("`nqueue on GPU {0}, started {1:yyyy-MM-dd HH:mm:ss}, commit {2}" -f
         $Gpu, (Get-Date), (git -C $Root rev-parse HEAD))
    foreach ($b in $mine) {
        if ((Get-State $b) -eq 'done') { Say "${b}: already done"; continue }
        if (Test-Failed $b) {
            Say "$b is NOT DONE: its checks failed earlier, going on" 'Red'
            continue
        }
        $steps = @('step1', 'step2', 'search')
        if (Test-Closed $b 'search') { $steps = @() }
        if ($TextBackbones -contains $b) { $steps += 'text' }
        foreach ($s in $steps) {
            if (-not (Invoke-Step $b $s)) {
                Say "$b is NOT DONE: left at --$s, going on" 'Red'
                break
            }
        }
    }
    $ended = $true
} finally {
    Say ("`n=== queue on GPU {0}, {1:yyyy-MM-dd HH:mm:ss}" -f $Gpu,
         (Get-Date)) 'Cyan'
    if (-not $ended) { Say 'the queue was STOPPED before its end' 'Red' }
    if ($Failures.Count -gt 0) {
        Say "$($Failures.Count) failed attempts, put right or not:" 'Yellow'
        foreach ($f in $Failures) { Say "  $f" 'Yellow' }
    }
    Show-States $mine
    if ($Left -gt 0) { Say "$Left of 4 backbones NOT DONE" 'Red' }
    else { Say 'all 4 backbones done' 'Green' }
    foreach ($x in $Log, $Kept, $lock) { if ($null -ne $x) { $x.Dispose() } }
}
if ($Left -gt 0) { exit 1 }
exit 0
