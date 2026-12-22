$root = Split-Path -Parent $PSScriptRoot
$public = Join-Path $root "public"
$examples = Join-Path $public "examples"

$items = @(
    Get-ChildItem $examples -Recurse -File |
    Where-Object {
        $_.Extension -match '^\.(mp4|webm|gif|png|jpg|jpeg|webp)$'
    } |
    ForEach-Object {
        $relative = $_.FullName.Substring($public.Length + 1).Replace('\', '/')
        $parts = $relative.Split('/')
        $url = '/' + (($parts | ForEach-Object {
            [Uri]::EscapeDataString($_)
        }) -join '/')

        $kind = "image"
        if ($_.Extension -match '^\.(mp4|webm)$') {
            $kind = "video"
        } elseif ($_.Extension -eq ".gif") {
            $kind = "gif"
        }

        [PSCustomObject]@{
            id = $relative
            dataset = $parts[1]
            title = $_.BaseName.Replace('-', ' ').Replace('_', ' ')
            url = $url
            kind = $kind
        }
    }
)

$json = ConvertTo-Json -InputObject $items -Depth 5
$output = Join-Path $root "src\data\media-examples.json"

[System.IO.File]::WriteAllText(
    $output,
    $json,
    (New-Object System.Text.UTF8Encoding($false))
)

Write-Host "Media index updated: $($items.Count) files" -ForegroundColor Green
