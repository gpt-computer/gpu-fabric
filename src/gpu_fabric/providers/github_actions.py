"""GitHub Actions adapter for CPU and build workloads.

GitHub-hosted runners are CPU-only unless a repository owner has explicitly
attached a self-hosted GPU runner. This adapter never assumes free GPU capacity
and never dispatches to a paid runner automatically.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import UnsupportedOperation
from gpu_fabric.models import JobSpec
from gpu_fabric.providers.base import BaseProvider, ProviderInfo, ProviderStatus, Submission
from gpu_fabric.utils.subprocess import CommandError, run_command, which


class GitHubActionsAdapter(BaseProvider):
    info = ProviderInfo(
        name="github-actions",
        execution="submit",
        supports_cpu=True,
        supports_gpu=False,
        description="CI workflows on GitHub-hosted CPU runners; no GPU and no automatic paid fallback.",
    )
    execution_mode = ExecutionMode.SUBMIT
    cost_model = CostModel.FREE_TIER

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="github-actions",
            execution_mode=ExecutionMode.SUBMIT,
            supports_cpu=True,
            supports_gpu=False,
            supports_ssh=False,
            supports_scheduled_execution=True,
            supports_remote_execution=True,
            supports_status_tracking=True,
            supports_cancellation=False,
            supports_artifact_collection=True,
            supports_checkpoints=False,
            supports_custom_docker=True,
            cost_model=CostModel.FREE_TIER,
            max_timeout_minutes=360,
            notes=(
                "GitHub-hosted runners are CPU-only. Self-hosted GPU runners are the "
                "repository owner's responsibility; private-repo minutes may be billed."
            ),
        )

    def health_check(self) -> ProviderHealth:
        gh = which("gh")
        if gh is None:
            return ProviderHealth(
                name="github-actions",
                healthy=False,
                detail="gh CLI not installed; workflow dispatch unavailable",
                authenticated=False,
            )
        repo = os.environ.get("GPU_FABRIC_GITHUB_REPO")
        return ProviderHealth(
            name="github-actions",
            healthy=bool(repo),
            detail="gh CLI present"
            + (f"; repo={repo}" if repo else "; set GPU_FABRIC_GITHUB_REPO"),
            authenticated=bool(repo),
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        warnings = super().validate_job(job)
        if job.resources.accelerator == "nvidia":
            warnings.append(
                "GitHub-hosted runners have no GPU; a self-hosted GPU runner is required"
            )
        return warnings

    def render_workflow(self, job: JobSpec) -> str:
        command = " ".join(_shell_quote(part) for part in job.command)
        return (
            f"name: gpu-fabric {job.id}\n"
            "on:\n"
            "  workflow_dispatch:\n"
            "permissions:\n"
            "  contents: read\n"
            "jobs:\n"
            f"  {job.id.replace('.', '-')}:\n"
            "    runs-on: ubuntu-latest\n"
            "    timeout-minutes: "
            f"{min(job.execution.timeout_minutes, 360)}\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "      - name: Run workload\n"
            f"        run: {command}\n"
        )

    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path:
        staging_dir.mkdir(parents=True, exist_ok=True)
        workflow = staging_dir / "workflow.yml"
        workflow.write_text(self.render_workflow(job), encoding="utf-8")
        (staging_dir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
        source = Path(job.source_dir)
        if not source.is_absolute():
            source = manifest_path.parent / source
        (staging_dir / "source-link.txt").write_text(str(source.resolve()), encoding="utf-8")
        return workflow

    def submit(self, job: JobSpec, manifest_path: Path, state_dir: Path) -> Submission:
        raise UnsupportedOperation(
            "GitHub Actions dispatch requires an explicit repository workflow. Run "
            "`gpu-fabric job export-github-actions` (prepare_job) and commit the workflow."
        )

    def submit_job(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission:
        repo = os.environ.get("GPU_FABRIC_GITHUB_REPO")
        workflow = os.environ.get("GPU_FABRIC_GITHUB_WORKFLOW")
        if not repo or not workflow:
            return self.submit(job, manifest_path, state_dir)
        if which("gh") is None:
            raise UnsupportedOperation("gh CLI is not installed")
        try:
            result = run_command(
                ["gh", "workflow", "run", workflow, "--repo", repo],
                timeout=120,
                check=True,
            )
        except CommandError as exc:
            raise UnsupportedOperation(f"GitHub Actions dispatch failed: {exc}") from exc
        staging = state_dir / "staging" / (run_id or job.id)
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, staging / "job.yaml")
        return Submission(
            external_id=f"{repo}:{workflow}",
            message=result.combined_output or "Workflow dispatch requested",
            staging_dir=staging,
        )

    def get_job_status(self, external_id: str) -> ProviderStatus:
        repo, _, workflow = external_id.partition(":")
        if which("gh") is None:
            raise UnsupportedOperation("gh CLI is not installed")
        try:
            result = run_command(
                [
                    "gh",
                    "run",
                    "list",
                    "--repo",
                    repo,
                    "--workflow",
                    workflow,
                    "--limit",
                    "1",
                    "--json",
                    "status,conclusion,databaseId",
                ],
                timeout=60,
                check=True,
            )
        except CommandError as exc:
            raise UnsupportedOperation(f"Could not query GitHub Actions: {exc}") from exc
        try:
            items = json.loads(result.stdout or "[]")
        except json.JSONDecodeError:
            items = []
        if not items:
            return ProviderStatus(external_id=external_id, state="unknown")
        item = items[0]
        status = str(item.get("status", "unknown")).lower()
        conclusion = str(item.get("conclusion") or "").lower()
        terminal = status == "completed"
        succeeded = True if conclusion == "success" else False if conclusion else None
        return ProviderStatus(
            external_id=external_id,
            state=conclusion or status,
            message=result.combined_output,
            terminal=terminal,
            succeeded=succeeded,
        )

    def cancel_job(self, external_id: str) -> bool:
        raise UnsupportedOperation("Cancel the run from the GitHub Actions UI or `gh run cancel`")

    def collect_artifacts(self, external_id: str, destination: Path) -> Path:
        raise UnsupportedOperation(
            "Use `gh run download` for the selected run; gpu-fabric does not guess run IDs"
        )


def _shell_quote(value: str) -> str:
    import shlex

    return shlex.quote(value)
