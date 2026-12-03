param(
    [ValidateSet("private", "public")]
    [string]$Visibility = "private",
    [string]$RepositoryName = "edge-crack-compression"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $RepoRoot

if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot ".git"))) {
    throw "Run this script from the project's Git checkout."
}

$Gh = Get-Command gh -ErrorAction SilentlyContinue
if (-not $Gh) {
    $DefaultGhPath = "C:\Program Files\GitHub CLI\gh.exe"
    if (-not (Test-Path -LiteralPath $DefaultGhPath)) {
        throw "GitHub CLI is not installed. Run: winget install --id GitHub.cli --exact"
    }
    $GhCommand = $DefaultGhPath
} else {
    $GhCommand = $Gh.Source
}

& $GhCommand auth status *> $null
if ($LASTEXITCODE -ne 0) {
    & $GhCommand auth login --hostname github.com --git-protocol https --web
}

$GitHubUser = (& $GhCommand api user --jq ".login").Trim()
if (-not $GitHubUser) {
    throw "Could not read the authenticated GitHub username."
}

$ConfiguredName = git config --local --get user.name
if (-not $ConfiguredName) {
    git config --local user.name $GitHubUser
}

$ConfiguredEmail = git config --local --get user.email
if (-not $ConfiguredEmail) {
    git config --local user.email "$GitHubUser@users.noreply.github.com"
}

if (git status --porcelain) {
    git add .
    git commit -m "Initialize edge crack compression project"
}

$Remotes = @(git remote)
$HasOrigin = $Remotes -contains "origin"
if (-not $HasOrigin) {
    & $GhCommand repo create $RepositoryName `
        --source . `
        --remote origin `
        --push `
        --$Visibility `
        --description "Paper-backed reference project for edge-deployed infrastructure crack segmentation"
} else {
    git push --set-upstream origin main
}

& $GhCommand repo edit `
    --add-topic crack-segmentation `
    --add-topic computer-vision `
    --add-topic model-compression `
    --add-topic edge-ai `
    --add-topic pytorch

$RepositoryUrl = (& $GhCommand repo view --json url --jq ".url").Trim()
Write-Output "Published: $RepositoryUrl"
