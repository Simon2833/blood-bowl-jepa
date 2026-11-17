# Kompilacja szablonu EE-dyplom (XeLaTeX + biber). Wymaga MiKTeX.
param(
    [string]$MainTex = "EE-dyplom.tex",
    [switch]$Magisterka
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Dyplom = Join-Path $Root "dyplom"
$Vendor = Join-Path $Dyplom "_vendor"
$SansRoot = Join-Path $Vendor "sourcesans_src\sourcesans"
$TdsTex = Join-Path $Vendor "tds\tex\latex\sourcesans"

if ($Magisterka) { $MainTex = "magisterka.tex" }

foreach ($p in @($Dyplom, (Join-Path $SansRoot "tex"), $TdsTex)) {
    if (-not (Test-Path $p)) {
        throw "Missing path: $p"
    }
}

$sep = [IO.Path]::PathSeparator
$texInputs = @(
    (Join-Path $SansRoot "tex"),
    $TdsTex,
    (Join-Path $Dyplom "")
) -join $sep
$env:TEXINPUTS = "$texInputs$sep$env:TEXINPUTS"
$fontDir = Join-Path $SansRoot "fonts"
$env:OPENTYPEFONTS = "$fontDir$sep$env:OPENTYPEFONTS"
$env:TTFONTS = "$fontDir$sep$env:TTFONTS"
$env:OSFONTDIR = "$fontDir//$sep$env:OSFONTDIR"
$env:T1FONTS = "$fontDir$sep$env:T1FONTS"
$xltxtra = Join-Path $Vendor "xltxtra"
if (Test-Path $xltxtra) {
    $env:TEXINPUTS = (Join-Path $xltxtra "tex\latex\xltxtra") + $sep + $env:TEXINPUTS
}

Push-Location $Dyplom
$base = [IO.Path]::GetFileNameWithoutExtension($MainTex)
$polski = Join-Path $Vendor "polski"
if (Test-Path $polski) {
    $env:TEXINPUTS = (Join-Path $polski "tex\latex\polski") + $sep + $env:TEXINPUTS
}
$steps = @(
    @("xelatex", "-interaction=nonstopmode", $MainTex),
    @("biber", $base)
)
if ($Magisterka -and (Get-Command makeglossaries -ErrorAction SilentlyContinue)) {
    $steps += ,@("makeglossaries", $base)
}
$steps += @(
    @("xelatex", "-interaction=nonstopmode", $MainTex),
    @("xelatex", "-interaction=nonstopmode", $MainTex)
)
foreach ($cmd in $steps) {
    Write-Host (">> " + ($cmd -join " "))
    & $cmd[0] @($cmd[1..($cmd.Length - 1)])
}
Pop-Location

$pdf = Join-Path $Dyplom ($base + ".pdf")
if (-not (Test-Path $pdf)) {
    throw "No PDF: $pdf"
}
$outName = if ($Magisterka) { "magisterka_przegląd_stanu_wiedzy.pdf" } else { "dyplom_template_demo.pdf" }
$out = Join-Path $Dyplom $outName
New-Item -ItemType Directory -Force -Path (Split-Path $out) | Out-Null
Copy-Item -Force $pdf $out
Write-Host "PDF: $pdf"
Write-Host "Copy: $out"
