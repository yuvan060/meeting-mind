$source = "C:\Users\yuvan\.gemini\antigravity\scratch\meeting-mind\.tools\pgvector-extracted"
$pg16 = "C:\Program Files\PostgreSQL\16"

Write-Host "Copying vector.dll to $pg16\lib..."
Copy-Item -Path "$source\lib\*" -Destination "$pg16\lib\" -Force

Write-Host "Copying extension SQL & control files to $pg16\share\extension..."
Copy-Item -Path "$source\share\extension\*" -Destination "$pg16\share\extension\" -Force

Write-Host "pgvector installation completed successfully!"
