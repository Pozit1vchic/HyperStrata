# Dot-source this file, or run: . ([ScriptBlock]::Create((.\hyperstrata.exe completion powershell | Out-String)))
# Session-only, no changes to PowerShell profile or policy. No runtime/model invocations on Tab.
$hyperStrataCompleter = {
    param($wordToComplete, $commandAst, $cursorPosition)
    $parts = @($commandAst.CommandElements | Where-Object { $_.Extent.StartOffset -lt $cursorPosition } | ForEach-Object { $_.Extent.Text })
    $commands = 'setup','tune','fetch','run','serve','models','info','benchmark','optimize','console','stop','profiles','profile-save','doctor','completion','client','connect','inspect','import-hf','perf-matrix','perf400-candidate','perf400-select','perf400-analyze','profile-request','quantize','prepare','fingerprint','cache','autotune','profile','help'
    $prev = if ($wordToComplete -and $parts.Count -gt 1) { $parts[-2] } else { $parts[-1] }
    $items = @()
    if ($parts.Count -le 1 -or ($parts.Count -eq 2 -and $wordToComplete)) { $items = $commands }
    elseif ($prev -eq '--tune-profile') { $items = 'auto','balanced','performance','quality','low-memory','custom' }
    elseif ($prev -eq '--vision-mode') { $items = 'auto','cpu','gpu','off' }
    elseif ($prev -eq '--policy') { $items = 'balanced','custom','maximum-performance','maximum-quality','perf400','ultra-low-memory' }
    elseif ($prev -in 'client','connect') { $items = if ($prev -eq 'client') {'codex','claude-code'} else {'codex','claude-code','opencode','cline','openai'} }
    elseif ($wordToComplete.StartsWith('-')) {
        $items = switch ($parts[1]) {
            'run' {'--config','--prompt','--preset','--max-tokens','--context','--tune-profile','--vision-mode','--mmproj','--image','--json','--help'}
            'serve' {'--config','--preset','--port','--open-console','--lazy','--tune-profile','--policy','--vision-mode','--mmproj','--help'}
            'setup' {'--models-dir','--config-dir','--read-sample','--json','--help'}
            'tune' {'--config','--quick','--full','--auto','--reset','--cancel','--select','--budget','--help'}
            'optimize' {'--tune-profile','--refresh','--help'}
            'benchmark' {'--config','--output','--tokens','--prompt','--help'}
            'info' {'--verify','--help'}
            'stop' {'--port','--help'}
            'console' {'--port','--help'}
            default {'--help'}
        }
    }
    else { return [System.Management.Automation.CompletionCompleters]::CompleteFilename($wordToComplete) }
    foreach ($s in $items) {
        if ($s.StartsWith($wordToComplete, [StringComparison]::OrdinalIgnoreCase)) {
            [System.Management.Automation.CompletionResult]::new($s,$s,'ParameterValue',$s)
        }
    }
}
Register-ArgumentCompleter -Native -CommandName 'hyperstrata','hyperstrata.exe','hyperstrata.cmd' -ScriptBlock $hyperStrataCompleter
