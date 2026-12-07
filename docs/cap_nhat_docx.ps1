# Open docs/bao_cao.docx in Word, update the table of contents and the lists of tables/figures,
# save, and export docs/bao_cao.pdf.
# Run: powershell -ExecutionPolicy Bypass -File docs/cap_nhat_docx.ps1 [-Name bao_cao_ngan]
# Do not call $doc.Fields.Update(): it hangs Word on this document.
# Keep the [string] casts below: passing a Join-Path result straight to ExportAsFixedFormat hangs Word.
# Keep this file ASCII-only: Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI.
param([string]$Name = "bao_cao")
[string]$docx = Join-Path $PSScriptRoot ($Name + ".docx")
[string]$pdf = Join-Path $PSScriptRoot ($Name + ".pdf")
$sw = [Diagnostics.Stopwatch]::StartNew()
function Write-Step($m) { Write-Output ("{0,6:N1}s {1}" -f $sw.Elapsed.TotalSeconds, $m) }
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($docx, $false, $false, $false)
    Write-Step ("opened " + $docx + " -> " + $pdf)
    $doc.Repaginate()
    Write-Step ("repaginated, " + $doc.ComputeStatistics(2) + " pages")
    if ($Name -eq "bao_cao_ngan") {
        # short report: single-spaced TOC so it fits on one page (-20, -21 = built-in styles TOC 1, TOC 2)
        foreach ($sid in -20, -21) {
            $st = $doc.Styles.Item($sid)
            $st.Font.Name = "Times New Roman"; $st.Font.Size = 13
            $st.Font.Bold = [int]($sid -eq -20)
            $pf = $st.ParagraphFormat
            $pf.LineSpacingRule = 5; $pf.LineSpacing = 12 * 1.15; $pf.SpaceAfter = 2; $pf.SpaceBefore = 0
        }
    }
    foreach ($t in $doc.TablesOfContents) { $t.Update() | Out-Null }
    Write-Step ("updated " + $doc.TablesOfContents.Count + " TOC fields")
    $doc.Save()
    Write-Step "saved"
    $doc.ExportAsFixedFormat($pdf, 17)   # 17 = PDF
    Write-Step "pdf"
    $doc.Close()
    if ($Name -eq "bao_cao_ngan") {
        # the submission copy (docs/221230965_<student name>.pdf) always mirrors the short report
        foreach ($f in Get-ChildItem -Path $PSScriptRoot -Filter "221230965_*.pdf") {
            Copy-Item -LiteralPath $pdf -Destination $f.FullName -Force
            Write-Step ("copied to " + $f.Name)
        }
    }
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    Write-Step "quit"
}
