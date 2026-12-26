import {
  AlertTriangle,
  Compass,
  Eye,
  FileWarning,
  History,
  Laptop,
  Lock,
  Scale,
  Server,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type {
  BoundaryNonWaivableReason,
  BoundaryPauseSummary,
  OverviewResponse,
  RunRecord,
} from "../api/client";
import { isLiveRun } from "../utils/specPartitions";

const NONWAIVABLE_DESCRIPTIONS: Record<BoundaryNonWaivableReason, string> = {
  spec_tampered: "Spec contract was modified mid-run; never waivable.",
  spec_restore_failed: "Spec contract restore check failed; never waivable.",
  symlink_escape: "Symlink resolves outside the isolated worktree root.",
  unsafe_path: "Path failed canonical safety validation.",
  unsupported_git_entry: "Unsupported Git entry (e.g. gitlink/submodule).",
  uncommitted_or_incomplete_tree: "Worktree has uncommitted or incomplete state.",
  untrusted_ignored_input: "Untrusted ignored input detected in worktree.",
  missing_boundary_evidence: "Boundary check evidence is unavailable on this host.",
  worktree_not_retained: "Paused worktree is no longer retained on disk.",
};

export function FindingCategoryBadge({ category }: { category: string }) {
  const normalized = category.trim().toLowerCase();

  if (normalized === "test_integrity") {
    return (
      <span
        data-finding-category="test_integrity"
        className="fc-pill fc-pill-rose"
        title="Test integrity audit finding"
      >
        <ShieldAlert className="h-3 w-3 shrink-0" />
        {category}
      </span>
    );
  }

  if (normalized === "scope_drift") {
    return (
      <span
        data-finding-category="scope_drift"
        className="fc-pill fc-pill-amber"
        title="Advisory scope drift finding"
      >
        <Compass className="h-3 w-3 shrink-0" />
        {category}
      </span>
    );
  }

  return (
    <span
      data-finding-category={normalized || "other"}
      className="fc-pill fc-pill-neutral"
    >
      {category}
    </span>
  );
}

interface BoundaryPolicyBadgesProps {
  allowedPathsMode?: OverviewResponse["allowed_paths_mode"] | null;
  testIntegrityMode?: OverviewResponse["test_integrity_mode"] | null;
}

function allowedModeTone(mode: string): string {
  if (mode === "advisory") return "fc-pill-emerald";
  if (mode === "mixed") return "fc-pill-amber";
  return "fc-pill-blue";
}

function testIntegrityTone(mode: string): string {
  if (mode === "audit") return "fc-pill-accent";
  if (mode === "hard") return "fc-pill-rose";
  if (mode === "mixed") return "fc-pill-amber";
  return "fc-pill-neutral";
}

export function BoundaryPolicyBadges({
  allowedPathsMode,
  testIntegrityMode,
}: BoundaryPolicyBadgesProps) {
  if (!allowedPathsMode && !testIntegrityMode) return null;

  return (
    <div
      data-testid="harness-policy-badges"
      className="flex flex-wrap items-center gap-1.5 text-xs"
    >
      <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--fc-text-muted)]">
        <Scale className="h-3.5 w-3.5 opacity-75" />
        <span>Boundary Policy:</span>
      </span>
      {allowedPathsMode ? (
        <span
          data-policy-badge="allowed_paths_mode"
          data-policy-value={allowedPathsMode}
          className={`fc-pill fc-mono ${allowedModeTone(allowedPathsMode)}`}
          title={
            allowedPathsMode === "mixed"
              ? "Projects in this workspace use different allowed_paths_mode settings."
              : allowedPathsMode === "advisory"
                ? "allowed_paths acts as an advisory scope hint; out-of-scope edits are audited by 0-Lesson Review."
                : "Specs with allowed_paths enforce hard Gate #2 boundaries on out-of-scope edits."
          }
        >
          allowed_paths_mode: {allowedPathsMode}
        </span>
      ) : null}
      {testIntegrityMode ? (
        <span
          data-policy-badge="test_integrity_mode"
          data-policy-value={testIntegrityMode}
          className={`fc-pill fc-mono ${testIntegrityTone(testIntegrityMode)}`}
          title={
            testIntegrityMode === "mixed"
              ? "Projects in this workspace use different test_integrity_mode settings."
              : testIntegrityMode === "audit"
                ? "New tests are permitted; modified or deleted tests are audited by 0-Lesson Review."
                : testIntegrityMode === "hard"
                  ? "Modified or deleted test files fail closed at Gate #2 unless explicitly authorized."
                  : "Operation-aware test integrity checks are disabled."
          }
        >
          test_integrity_mode: {testIntegrityMode}
        </span>
      ) : null}
    </div>
  );
}

interface BoundaryPausePanelProps {
  pause: BoundaryPauseSummary;
  compact?: boolean;
}

export function isRemoteBoundaryPause(pause: BoundaryPauseSummary): boolean {
  if (typeof pause.remote_owned === "boolean") return pause.remote_owned;
  if (!pause.executor_host) return false;
  return !pause.run_id?.trim();
}

export function BoundaryPausePanel({
  pause,
  compact = false,
}: BoundaryPausePanelProps) {
  const remote = isRemoteBoundaryPause(pause);
  const paths = pause.offending_paths ?? [];
  const totalOffending = Math.max(pause.offending_count ?? 0, paths.length);
  const visiblePaths = compact ? paths.slice(0, 3) : paths;
  const overflowCount = Math.max(0, totalOffending - visiblePaths.length);
  const nonwaivableReasons = pause.nonwaivable_reasons ?? [];
  const sizeClass = compact ? "!text-[10px]" : "";

  return (
    <div
      data-testid="boundary-pause-panel"
      className="space-y-2 rounded-md border border-[var(--fc-border)] bg-[var(--fc-surface)] p-2.5 text-xs"
    >
      <div className="flex flex-wrap items-center gap-1.5">
        {remote ? (
          <span
            data-boundary-host-scope="remote"
            className={`fc-pill fc-pill-blue fc-mono ${sizeClass}`}
            title={`Boundary pause originated on remote host ${pause.executor_host}`}
          >
            <Server className="h-3 w-3 shrink-0" />
            Remote host · {pause.executor_host}
          </span>
        ) : pause.executor_host ? (
          <span
            data-boundary-host-scope="local"
            className={`fc-pill fc-pill-emerald fc-mono ${sizeClass}`}
            title={`Local owner host ${pause.executor_host}`}
          >
            <Laptop className="h-3 w-3 shrink-0" />
            Local host · {pause.executor_host}
          </span>
        ) : pause.waivable ? (
          <span
            data-boundary-host-scope="local"
            className={`fc-pill fc-pill-emerald fc-mono ${sizeClass}`}
          >
            <Laptop className="h-3 w-3 shrink-0" />
            Local actionable
          </span>
        ) : null}

        {pause.waivable && !remote ? (
          <span
            data-boundary-waivable="true"
            className={`fc-pill fc-pill-amber ${sizeClass}`}
          >
            <ShieldCheck className="h-3 w-3 shrink-0" />
            Waivable · Local Actionable
          </span>
        ) : (
          <span
            data-boundary-waivable="false"
            className={`fc-pill fc-pill-rose ${sizeClass}`}
          >
            <Lock className="h-3 w-3 shrink-0" />
            {remote ? "Remote-Only Approval" : "Non-waivable"}
          </span>
        )}

        {pause.has_active_approval ? (
          <span className={`fc-pill fc-pill-emerald ${sizeClass}`}>
            <ShieldCheck className="h-3 w-3 shrink-0" />
            Active Approval Grant
          </span>
        ) : null}

        {!compact && pause.head_sha ? (
          <span
            className="fc-pill fc-pill-neutral fc-mono"
            title={pause.head_sha}
          >
            HEAD {pause.head_sha.slice(0, 8)}
          </span>
        ) : null}

        {!compact && pause.run_id ? (
          <span className="fc-pill fc-pill-neutral fc-mono">
            run {pause.run_id}
          </span>
        ) : null}
      </div>

      {remote ? (
        <div className="text-[11px] text-[var(--fc-text-secondary)]">
          Lossless boundary approval is owner-host-only; approve on{" "}
          <code className="fc-mono font-medium">{pause.executor_host}</code> or
          retry from a clean worktree.
        </div>
      ) : null}

      {nonwaivableReasons.length > 0 ? (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-medium text-[var(--fc-rose)]">
            Non-waivable reasons:
          </span>
          {nonwaivableReasons.map((reason) => (
            <span
              key={reason}
              data-nonwaivable-reason={reason}
              className={`fc-pill fc-pill-rose fc-mono ${sizeClass}`}
              title={NONWAIVABLE_DESCRIPTIONS[reason] ?? reason}
            >
              {reason}
            </span>
          ))}
        </div>
      ) : null}

      {totalOffending > 0 ? (
        <div className="space-y-1">
          <div className="text-[11px] text-[var(--fc-text-muted)]">
            Offending paths ({totalOffending})
          </div>
          <div className="flex flex-wrap items-center gap-1">
            {visiblePaths.map((filePath) => (
              <code
                key={filePath}
                className={`fc-pill fc-pill-neutral fc-mono max-w-full truncate ${sizeClass}`}
                title={filePath}
              >
                {filePath}
              </code>
            ))}
            {overflowCount > 0 ? (
              <span
                data-testid="boundary-offending-overflow"
                className={`fc-pill fc-pill-amber fc-mono ${sizeClass}`}
              >
                +{overflowCount} more
              </span>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
}

export interface ApprovalClassification {
  kind: "active_exact" | "active_descendant" | "historical";
  label: string;
}

export function classifyBoundaryApproval(
  run: Pick<
    RunRecord,
    | "id"
    | "phase"
    | "stage"
    | "base_sha"
    | "head_sha"
    | "needs_human_gate"
    | "boundary_check"
    | "boundary_approval"
  >,
): ApprovalClassification | null {
  const grant = run.boundary_approval;
  if (!grant) return null;

  const sameRun = !grant.run_id || grant.run_id === run.id;
  const sameBase = !run.base_sha || grant.base_sha === run.base_sha;
  const isPausedOnBoundary =
    run.phase === "needs_human" &&
    run.needs_human_gate === "path_boundary_violation";
  const checkFailed = run.boundary_check?.passed === false;

  if (
    sameRun &&
    sameBase &&
    isLiveRun(run as RunRecord) &&
    run.head_sha &&
    !isPausedOnBoundary &&
    !checkFailed
  ) {
    if (grant.head_sha === run.head_sha) {
      return { kind: "active_exact", label: "Current Active Grant" };
    }
    return {
      kind: "active_descendant",
      label: "Current Active Grant (Descendant)",
    };
  }

  return {
    kind: "historical",
    label: "Historical Approval",
  };
}

interface BoundaryIntegrityTelemetryProps {
  run: Pick<
    RunRecord,
    | "id"
    | "phase"
    | "stage"
    | "base_sha"
    | "head_sha"
    | "needs_human_gate"
    | "boundary_check"
    | "boundary_approval"
  >;
}

export function BoundaryIntegrityTelemetry({
  run,
}: BoundaryIntegrityTelemetryProps) {
  const check = run.boundary_check ?? null;
  const grant = run.boundary_approval ?? null;

  if (!check && !grant) return null;

  const verificationControl = check?.verification_control_files ?? [];
  const modifiedTests = check?.modified_or_deleted_test_files ?? [];
  const addedTests = check?.added_test_files ?? [];
  const advisoryOutside = check?.advisory_outside_allowed ?? [];
  const nonwaivableReasons = check?.nonwaivable_reasons ?? [];
  const diffStats = check?.diff_stats ?? null;
  const audited = Boolean(check?.audited_by_review);

  const hasDiffStats = Boolean(
    diffStats &&
      (diffStats.files_changed > 0 ||
        diffStats.insertions > 0 ||
        diffStats.deletions > 0 ||
        diffStats.binary_files > 0 ||
        diffStats.exceeds_budget),
  );

  const hasIntegritySignals =
    verificationControl.length > 0 ||
    modifiedTests.length > 0 ||
    advisoryOutside.length > 0 ||
    Boolean(diffStats?.exceeds_budget);

  const hasAnyContent =
    Boolean(grant) ||
    hasIntegritySignals ||
    hasDiffStats ||
    addedTests.length > 0 ||
    nonwaivableReasons.length > 0 ||
    audited ||
    check?.passed === false;

  if (!hasAnyContent) return null;

  const approvalState = classifyBoundaryApproval(run);
  const isResumed = run.phase !== "needs_human";

  const signalGroups: Array<{
    key: string;
    label: string;
    paths: string[];
    detectedTone: string;
  }> = [
    {
      key: "verification_control_files",
      label: "Verification control",
      paths: verificationControl,
      detectedTone: "fc-pill-amber",
    },
    {
      key: "modified_or_deleted_test_files",
      label: "Modified/deleted tests",
      paths: modifiedTests,
      detectedTone: "fc-pill-rose",
    },
    {
      key: "advisory_outside_allowed",
      label: "Advisory outside allowed",
      paths: advisoryOutside,
      detectedTone: "fc-pill-amber",
    },
  ].filter((group) => group.paths.length > 0);

  return (
    <div
      data-testid="boundary-integrity-telemetry"
      className="space-y-2 rounded-lg border border-[var(--fc-border)] bg-[var(--fc-surface-recessed)] px-3 py-2.5 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-medium text-[var(--fc-text-secondary)]">
            Boundary &amp; Integrity Telemetry
          </span>

          {check ? (
            audited ? (
              <span
                data-audit-state="audited"
                className="fc-pill fc-pill-emerald"
                title="Boundary and integrity signals were audited by 0-Lesson Independent Review"
              >
                <ShieldCheck className="h-3 w-3 shrink-0" />
                Audited by 0-Lesson Review
              </span>
            ) : hasIntegritySignals || check.passed === false ? (
              <span
                data-audit-state="detected"
                className="fc-pill fc-pill-amber"
                title="Signals detected deterministically by control plane; not yet audited by 0-Lesson Review"
              >
                <Eye className="h-3 w-3 shrink-0" />
                Detected (Not Yet Audited)
              </span>
            ) : (
              <span
                data-audit-state="clean"
                className="fc-pill fc-pill-neutral"
              >
                <ShieldCheck className="h-3 w-3 shrink-0 opacity-75" />
                Boundary Clean
              </span>
            )
          ) : null}

          {grant && approvalState ? (
            <span
              data-approval-state={approvalState.kind}
              className={`fc-pill fc-mono ${
                approvalState.kind === "historical"
                  ? "fc-pill-neutral"
                  : "fc-pill-emerald"
              }`}
              title={`Approved SHA ${grant.head_sha} (${grant.approved_entries?.length ?? 0} file(s))`}
            >
              {approvalState.kind === "historical" ? (
                <History className="h-3 w-3 shrink-0" />
              ) : (
                <ShieldCheck className="h-3 w-3 shrink-0" />
              )}
              <span>{approvalState.label}</span>
              <span className="opacity-75">· {grant.head_sha.slice(0, 8)}</span>
            </span>
          ) : null}
        </div>

        {hasDiffStats && diffStats ? (
          <div
            data-testid="diff-budget-stats"
            className="flex flex-wrap items-center gap-1.5 fc-mono text-[11px]"
          >
            <span className="fc-pill fc-pill-neutral">
              {diffStats.files_changed} file
              {diffStats.files_changed === 1 ? "" : "s"} · +
              {diffStats.insertions} / -{diffStats.deletions}
              {diffStats.binary_files > 0
                ? ` · ${diffStats.binary_files} bin`
                : ""}
            </span>
            {diffStats.exceeds_budget ? (
              <span
                data-testid="diff-budget-warning"
                className="fc-pill fc-pill-amber"
                title={`Exceeds advisory warning budget (${diffStats.max_files_warning} files / ${diffStats.max_lines_warning} lines)`}
              >
                <AlertTriangle className="h-3 w-3 shrink-0" />
                Budget Warning
              </span>
            ) : null}
          </div>
        ) : null}
      </div>

      {signalGroups.length > 0 ? (
        <div className="space-y-1.5">
          {signalGroups.map((group) => (
            <div
              key={group.key}
              data-boundary-signal={group.key}
              className="flex flex-wrap items-center gap-1.5 text-[11px]"
            >
              <span
                className={`fc-pill ${
                  audited ? "fc-pill-emerald" : group.detectedTone
                }`}
              >
                <FileWarning className="h-3 w-3 shrink-0" />
                <span>
                  {group.label} ({group.paths.length}) ·{" "}
                  {audited ? "Audited" : "Detected"}
                </span>
              </span>
              {group.paths.slice(0, 6).map((p) => (
                <code
                  key={p}
                  className="fc-pill fc-pill-neutral fc-mono max-w-[260px] truncate"
                  title={p}
                >
                  {p}
                </code>
              ))}
              {group.paths.length > 6 ? (
                <span className="fc-pill fc-pill-neutral fc-mono">
                  +{group.paths.length - 6} more
                </span>
              ) : null}
            </div>
          ))}
        </div>
      ) : null}

      {addedTests.length > 0 ? (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="fc-pill fc-pill-emerald">
            +{addedTests.length} added test file
            {addedTests.length === 1 ? "" : "s"}
          </span>
          {addedTests.slice(0, 4).map((p) => (
            <code
              key={p}
              className="fc-pill fc-pill-neutral fc-mono max-w-[260px] truncate"
              title={p}
            >
              {p}
            </code>
          ))}
          {addedTests.length > 4 ? (
            <span className="fc-pill fc-pill-neutral fc-mono">
              +{addedTests.length - 4} more
            </span>
          ) : null}
        </div>
      ) : null}

      {!isResumed && nonwaivableReasons.length > 0 ? (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="font-medium text-[var(--fc-rose)]">
            Non-waivable:
          </span>
          {nonwaivableReasons.map((reason) => (
            <span
              key={reason}
              data-nonwaivable-reason={reason}
              className="fc-pill fc-pill-rose fc-mono"
              title={NONWAIVABLE_DESCRIPTIONS[reason] ?? reason}
            >
              {reason}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}
