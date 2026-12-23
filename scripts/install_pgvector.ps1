param(
    [Parameter(Mandatory = $true)]
    [string]$SourceDir,
    [string]$PgRoot = "C:\Program Files\PostgreSQL\16"
)

$ErrorActionPreference = "Stop"

Write-Host "Copying vector.dll to $PgRoot\lib..."
Copy-Item -Path (Join-Path $SourceDir "lib\*") -Destination (Join-Path $PgRoot "lib\") -Force

Write-Host "Copying extension SQL & control files to $PgRoot\share\extension..."
Copy-Item -Path (Join-Path $SourceDir "share\extension\*") -Destination (Join-Path $PgRoot "share\extension\") -Force

Write-Host "pgvector installation completed successfully!"
