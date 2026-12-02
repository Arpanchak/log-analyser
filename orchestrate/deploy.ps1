# Deploys the log-analyser MCP toolkit and the 6 Orchestrate agents.
#
# Prerequisites:
#   pip install ibm-watsonx-orchestrate
#   orchestrate env add -n <name> -u <instance-url> --type ibm_iam   # or mcsp / developer edition
#   orchestrate env activate <name>
#
# Usage:  .\orchestrate\deploy.ps1 -McpUrl "https://<host>/mcp"
param(
    [Parameter(Mandatory = $true)][string]$McpUrl,
    [string]$ToolkitName = "log_analyser_tools"
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

function Invoke-Orchestrate {
    & orchestrate @args
    if ($LASTEXITCODE -ne 0) { throw "orchestrate $($args -join ' ') failed ($LASTEXITCODE)" }
}

# 1. Remote MCP toolkit exposing all 15 tools.
#    Re-running: remove the old toolkit first (orchestrate toolkits remove -n $ToolkitName).
Invoke-Orchestrate toolkits add --kind mcp --name $ToolkitName `
    --description "CI failure log analyser: parse logs, classify failures, patch, rerun, GitHub issues/PRs" `
    --url $McpUrl --transport streamable_http --tools "*"

# 2. Confirm the tool names match the "log_analyser_tools:<tool>" references used in the agent YAMLs.
Invoke-Orchestrate tools list

# 3. Collaborators first, supervisor last (it references them). Import creates a draft; deploy makes it live.
foreach ($f in "project_agent", "analysis_agent", "fix_agent", "github_agent", "ci_triage_orchestrator", "log_analysis_engine") {
    Invoke-Orchestrate agents import -f (Join-Path $here "agents\$f.yaml")
    Invoke-Orchestrate agents deploy -n $f
}

Invoke-Orchestrate agents list
Write-Host "Done. Chat with 'ci_triage_orchestrator' (orchestrate chat start)."
