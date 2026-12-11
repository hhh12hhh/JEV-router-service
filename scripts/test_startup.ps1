$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$EnvPath = Join-Path $Root ".env"
$Config = @{}

if (Test-Path $EnvPath) {
    Get-Content $EnvPath -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $key, $value = $line.Split("=", 2)
            $Config[$key.Trim()] = $value.Trim().Trim('"').Trim("'")
        }
    }
}

function Get-Config($Name, $Default) {
    if ($Config.ContainsKey($Name) -and $Config[$Name]) {
        return $Config[$Name]
    }
    return $Default
}

function Assert-True($Condition, $Message) {
    if (-not $Condition) { throw $Message }
}

$Active = Get-Config "ACTIVE_MODEL" (Get-Config "DEFAULT_JEV_MODEL" "JEV27")
$Port = [int](Get-Config "PORT" "8200")
$WaitSeconds = [int](Get-Config "STARTUP_WAIT_SECONDS" "1800")
$RequestTimeout = [int](Get-Config "TEST_REQUEST_TIMEOUT_SECONDS" "180")
$Base = "http://127.0.0.1:$Port"

$Headers = @{}
$ServiceKey = Get-Config "SERVICE_API_KEY" ""
if ($ServiceKey) { $Headers["Authorization"] = "Bearer $ServiceKey" }

$selector = $Active.ToLower()
switch -Regex ($selector) {
    "^(jev27|autotrust/jev-27b|jev-27b|jev-local)$" {
        $ExpectedModel = Get-Config "JEV27_MODEL" "autotrust/JEV-27B"
        $IsRemote = $false
        break
    }
    "^(knowline_26b|pelaai/knowline-26b-a4b-gen2.5|knowline-26b|knowline-26b-a4b)$" {
        $ExpectedModel = Get-Config "KNOWLINE_26B_MODEL" "PelaAI/KnowLine-26B-A4B-Gen2.5"
        $IsRemote = $false
        break
    }
    "^(openjev_11|openjev/openjev-1.1|openjev|openjev-1.1|openjev-27b|open-jev)$" {
        $ExpectedModel = Get-Config "OPENJEV_11_MODEL" "openjev/OpenJev-1.1"
        $IsRemote = $false
        break
    }
    "^(glide_27b|fastino/glide-27b|glide|glide-27b|fastino/glide)$" {
        $ExpectedModel = Get-Config "GLIDE_27B_MODEL" "fastino/GLiDE-27B"
        $IsRemote = $false
        break
    }
    "^(typesafe|jev-latest|jev)$" {
        $ExpectedModel = Get-Config "JEV_MODEL" "jev-latest"
        $IsRemote = $true
        break
    }
    default { throw "Unknown ACTIVE_MODEL=$Active" }
}

Write-Host "ACTIVE_MODEL=$Active expected_model=$ExpectedModel gateway=$Base"

$Deadline = (Get-Date).AddSeconds($WaitSeconds)
$Ready = $null
while ((Get-Date) -lt $Deadline) {
    try {
        $Ready = Invoke-RestMethod -Uri "$Base/health/ready" -Headers $Headers -TimeoutSec 10
        break
    } catch {
        Start-Sleep -Seconds 5
    }
}
Assert-True ($null -ne $Ready) "gateway did not become ready within $WaitSeconds seconds"
Write-Host "[ok] /health/ready model=$($Ready.model)"

$Models = Invoke-RestMethod -Uri "$Base/v1/models" -Headers $Headers -TimeoutSec 30
$ModelList = @($Models.models)
Assert-True ($ModelList.Count -eq 1) "/v1/models must list exactly one model"
Assert-True ($ModelList[0].name -eq $ExpectedModel) "model mismatch: $($ModelList[0].name) != $ExpectedModel"
Write-Host "[ok] /v1/models $($ModelList[0].name)"

$Body = @{
    model = $ExpectedModel
    state = "Customer message: order 4821 was delivered to the wrong address and the customer wants it re-sent today."
    questions = @{
        route = @{
            type = "choice"
            instructions = "Which team should handle this?"
            criteria = @{
                billing = "Payments, invoices, refunds"
                shipping = "Delivery or address issues"
                technical = "Bugs or outages"
            }
        }
        urgent = @{
            type = "noul"
            instructions = "Is the request time-sensitive?"
        }
        priority = @{
            type = "score"
            instructions = "How urgent is this?"
            criteria = @("none", "low", "medium", "high", "urgent", "critical")
        }
    }
} | ConvertTo-Json -Depth 10

$Response = Invoke-RestMethod -Uri "$Base/v1/systemone" -Method Post -Headers $Headers `
    -ContentType "application/json" -Body $Body -TimeoutSec $RequestTimeout

Assert-True ($null -ne $Response.answers) "response has no answers"
Assert-True ($Response.answers.route.type -eq "choice") "route is not choice"
Assert-True ($Response.answers.urgent.type -eq "noul") "urgent is not noul"
Assert-True ($Response.answers.priority.type -eq "score") "priority is not score"
Assert-True ([double]$Response.answers.urgent.noul -ge 0 -and [double]$Response.answers.urgent.noul -le 1) "noul out of range"

$RouteSum = ($Response.answers.route.probabilities.PSObject.Properties |
    Measure-Object -Property Value -Sum).Sum
$ScoreSum = ($Response.answers.priority.probabilities.PSObject.Properties |
    Measure-Object -Property Value -Sum).Sum
Assert-True ($RouteSum -ge 0.97 -and $RouteSum -le 1.03) "route probabilities sum to $RouteSum"
Assert-True ($ScoreSum -ge 0.97 -and $ScoreSum -le 1.03) "score probabilities sum to $ScoreSum"
Assert-True ($null -ne $Response.usage.input_tokens) "usage.input_tokens missing"
Assert-True ($null -ne $Response.usage.output_tokens) "usage.output_tokens missing"
if (-not $IsRemote) {
    Assert-True ($Response.model -eq $ExpectedModel) "response model mismatch: $($Response.model)"
}

Write-Host ("[PASS] route={0} urgent={1:N3} priority={2:N2}" -f `
    $Response.answers.route.choice, `
    [double]$Response.answers.urgent.noul, `
    [double]$Response.answers.priority.score)
