# Jednorazowo: repozytorium pakietow MiKTeX (gdy brak polyglossia / sourcesans itd.)
$url = "https://ctan.gust.org.pl/tex-archive/systems/win32/miktex/tm/packages/"
Write-Host "Ustawiam mirror: $url"
& mpm --set-repository=$url
Write-Host "OK. Mozesz: miktex packages install sourcesans"
