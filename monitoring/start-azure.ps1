$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
$previous = $env:PROMETHEUS_CONFIG
try {
    $fqdn = az containerapp show -g rg-enterprise-rag -n enterprise-rag-api --query properties.configuration.ingress.fqdn -o tsv --only-show-errors
    if ($LASTEXITCODE -ne 0 -or $fqdn -notmatch '^enterprise-rag-api\.[a-z0-9.-]+\.azurecontainerapps\.io$') {
        throw "Cannot verify Azure hostname"
    }
    ConvertTo-Json -InputObject @(@{targets=@($fqdn)}) -Depth 4 |
        Set-Content monitoring/azure-targets.json -Encoding ascii
    $env:PROMETHEUS_CONFIG = 'azure.yml'
    docker compose up -d --no-deps prometheus grafana
    if ($LASTEXITCODE) { throw "Docker Compose failed" }
    docker exec enterprise-rag-prometheus promtool check config /etc/prometheus/azure.yml
    if ($LASTEXITCODE) { throw "Prometheus configuration failed" }
    $target = $null
    $grafana = $null
    foreach ($attempt in 1..24) {
        Start-Sleep -Seconds 5
        try {
            $grafana = Invoke-RestMethod http://127.0.0.1:3000/api/health -TimeoutSec 4
            $target = (Invoke-RestMethod http://127.0.0.1:9090/api/v1/targets -TimeoutSec 4).data.activeTargets |
                Where-Object { $_.scrapeUrl -eq "https://$fqdn/metrics" }
        } catch { continue }
        if ($target.health -eq 'up' -and $grafana.database -eq 'ok') {
            Write-Output 'Azure UP - http://localhost:3000/d/enterprise-rag-live'
            return
        }
    }
    throw "Grafana=$($grafana.database) Azure=$($target.health) $($target.lastError). Check http://localhost:9090/targets"
} finally {
    $env:PROMETHEUS_CONFIG = $previous
    Pop-Location
}
