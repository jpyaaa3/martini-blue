$ErrorActionPreference = 'Stop'
$base = 'https://raw.githubusercontent.com/xingchenzhang/VIFB/22b2ea9d91499cc5962d9bdcae9c290270f0fade/methods/GFF'
foreach ($name in 'GFF.m','guidedfilter.m','boxfilter.m') {
    Invoke-WebRequest -UseBasicParsing "$base/$name" -OutFile (Join-Path $PSScriptRoot $name)
}
$src = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'GFF.m')
$src = $src.Replace('function [F] = GFF(I,r1,eps1,r2,eps2)', 'function [F] = GFF_open(I,preferRight,r1,eps1,r2,eps2)')
$src = $src.Replace('P = IWconstruct(S);', 'P = cat(3,double(~preferRight),double(preferRight));')
Set-Content -Encoding ascii -LiteralPath (Join-Path $PSScriptRoot 'GFF_open.m') -Value $src
