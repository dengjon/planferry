import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  HarnessSnapshot,
  OverviewResponse,
  RunDetail,
  RunRecord,
  SpecView,
} from "../api/client";
import { HarnessView } from "../views/HarnessView";
import { RunsView } from "../views/RunsView";
import { SpecsView } from "../views/SpecsView";
import { classifyBoundaryApproval, isRemoteBoundaryPause } from "./BoundarySignals";
import { SpecDrawer } from "./SpecDrawer";
import { StacksDagView } from "./StacksDagView";

function makeSpec(overrides: Partial<SpecView>): SpecView {
  return {
    id: "FEAT-001",
    slug: "sample",
    title: "Sample Spec",
    kind: "feat",
    status: "ready",
    target_branch: "main",
    base_sync_strategy: "trial_merge",
    dispatch_mode: "any",
    depends_on: [],
    dependents: [],
    unmet_dependencies: [],
    reviewers: [],
    allowed_paths: [],
    authorized_protected_paths: [],
    body_markdown: "",
    file_path: "specs/active/FEAT-001-sample/spec.md",
    archived: false,
    spec_review: false,
    spec_approved: true,
    integration_review: true,
    wait_for_branch_specs: true,
    runs_count: 0,
    autofix_round: 0,
    branch_merged_count: 0,
    branch_total_count: 0,
    branch_member_ids: [],
    pending_branch_specs: [],
    landed_on_default_branch: false,
    gate_reason: "",
    ...overrides,
  };
}

describe("StacksDagView: multi-project default branches, promotion member isolation, and cycles", () => {
  it("groups multi-project default branches cleanly without treating 'multi' as a branch and respects promotion member IDs", () => {
    const specs: SpecView[] = [
      makeSpec({
        id: "ALPHA-1",
        project_id: "alpha",
        project_default_branch: "main",
        target_branch: "main",
        title: "Alpha standalone on main",
      }),
      makeSpec({
        id: "BETA-1",
        project_id: "beta",
        project_default_branch: "master",
        target_branch: "master",
        title: "Beta standalone on master",
      }),
      makeSpec({
        id: "FEAT-10",
        project_id: "alpha",
        project_default_branch: "main",
        target_branch: "feat/stack-a",
        title: "Stack A member",
      }),
      makeSpec({
        id: "FEAT-UNRELATED",
        project_id: "alpha",
        project_default_branch: "main",
        target_branch: "feat/stack-a",
        title: "Not in promo member list",
      }),
      makeSpec({
        id: "PROMOTE-10",
        project_id: "alpha",
        project_default_branch: "main",
        target_branch: "main",
        promote_from: "feat/stack-a",
        branch_member_ids: ["FEAT-10"],
        branch_total_count: 1,
        branch_merged_count: 0,
        title: "Promote Stack A",
      }),
    ];

    render(
      <StacksDagView
        specs={specs}
        defaultBranch="multi"
        showProjectBadge
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    // Never renders "Standalone (multi)"
    expect(screen.queryByText(/Standalone \(multi\)/i)).not.toBeInTheDocument();

    // Standalone section contains both ALPHA-1 (main) and BETA-1 (master) with no branch progress meter
    const standalone = screen.getByLabelText("Stack Standalone (Default Branches)");
    expect(within(standalone).getByText("ALPHA-1")).toBeInTheDocument();
    expect(within(standalone).getByText("BETA-1")).toBeInTheDocument();
    expect(within(standalone).queryByText(/merged$/i)).not.toBeInTheDocument();

    // Promotion stack owned by PROMOTE-10 includes FEAT-10 (not FEAT-UNRELATED) and shows promotion arrow + progress
    const branchStacks = screen.getAllByLabelText("Stack alpha feat/stack-a");
    const promoStack = branchStacks.find(
      (section) => within(section).queryAllByText("PROMOTE-10").length > 0,
    )!;
    expect(promoStack).toBeTruthy();
    expect(within(promoStack).getByText("feat/stack-a -> main")).toBeInTheDocument();
    expect(
      within(promoStack).getByRole("button", { name: "PROMOTE-10" }),
    ).toBeInTheDocument();
    expect(within(promoStack).getByText("0/1 merged")).toBeInTheDocument();
    expect(within(promoStack).getByText("FEAT-10")).toBeInTheDocument();
    expect(
      within(promoStack).queryByText("FEAT-UNRELATED"),
    ).not.toBeInTheDocument();

    // Unpromoted lane for FEAT-UNRELATED shows plain branch name (never "-> main") while keeping merge progress
    const unpromotedStack = branchStacks.find(
      (section) => within(section).queryAllByText("PROMOTE-10").length === 0,
    )!;
    expect(unpromotedStack).toBeTruthy();
    expect(within(unpromotedStack).getByText("FEAT-UNRELATED")).toBeInTheDocument();
    expect(within(unpromotedStack).getByText("feat/stack-a")).toBeInTheDocument();
    expect(
      within(unpromotedStack).queryByText(/feat\/stack-a\s*->/i),
    ).not.toBeInTheDocument();
    expect(within(unpromotedStack).getByText("0/1 merged")).toBeInTheDocument();
  });

  it("renders unpromoted non-default branch lanes without a default-branch promotion arrow while keeping merge progress", () => {
    const onSelectSpec = vi.fn();
    const specs: SpecView[] = [
      makeSpec({
        id: "FIX-101",
        project_default_branch: "master",
        target_branch: "test/basic_func_v0.0.1",
        status: "merged",
        title: "Merged branch spec",
      }),
      makeSpec({
        id: "FIX-102",
        project_default_branch: "master",
        target_branch: "test/basic_func_v0.0.1",
        status: "ready",
        title: "Pending branch spec",
      }),
      makeSpec({
        id: "FIX-200",
        project_default_branch: "master",
        target_branch: "master",
        status: "merged",
        title: "Standalone master spec",
      }),
      makeSpec({
        id: "FEAT-301",
        project_default_branch: "master",
        target_branch: "feat/release-line",
        status: "merged",
        title: "Promoted branch member",
      }),
      makeSpec({
        id: "PROMOTE-301",
        project_default_branch: "master",
        target_branch: "master",
        promote_from: "feat/release-line",
        branch_member_ids: ["FEAT-301"],
        branch_merged_count: 1,
        branch_total_count: 1,
        status: "ready",
        title: "Promote release line to master",
      }),
    ];

    render(
      <StacksDagView
        specs={specs}
        defaultBranch="master"
        onSelectSpec={onSelectSpec}
        onOpenRun={vi.fn()}
      />,
    );

    // Unpromoted non-default branch lane renders plain branch badge without "-> master" and retains progress meter
    const unpromotedLane = screen.getByLabelText("Stack test/basic_func_v0.0.1");
    const unpromotedHeader = unpromotedLane.querySelector("header") as HTMLElement;
    expect(
      within(unpromotedHeader).getByText("test/basic_func_v0.0.1"),
    ).toBeInTheDocument();
    expect(
      within(unpromotedHeader).queryByText(/->\s*master/i),
    ).not.toBeInTheDocument();
    expect(
      unpromotedHeader.querySelector(".fc-pill-accent"),
    ).toBeNull();
    expect(
      unpromotedHeader.querySelector(".fc-pill-neutral"),
    ).not.toBeNull();
    expect(within(unpromotedHeader).getByText("1/2 merged")).toBeInTheDocument();

    // Explicit Promotion stack keeps accent promotion arrow, clickable PROMOTE-* button, and progress meter
    const promoLane = screen.getByLabelText("Stack feat/release-line");
    const promoHeader = promoLane.querySelector("header") as HTMLElement;
    expect(
      within(promoHeader).getByText("feat/release-line -> master"),
    ).toBeInTheDocument();
    expect(promoHeader.querySelector(".fc-pill-accent")).not.toBeNull();
    expect(within(promoHeader).getByText("1/1 merged")).toBeInTheDocument();
    const promoBtn = within(promoHeader).getByRole("button", {
      name: "PROMOTE-301",
    });
    fireEvent.click(promoBtn);
    expect(onSelectSpec).toHaveBeenCalledWith("PROMOTE-301", undefined);

    // Standalone default-branch lane stays plain with no progress meter
    const standaloneLane = screen.getByLabelText("Stack Standalone (master)");
    expect(
      within(standaloneLane).getByText("Standalone (master)"),
    ).toBeInTheDocument();
    expect(
      within(standaloneLane).queryByText(/merged$/i),
    ).not.toBeInTheDocument();
  });

  it("explicitly detects and badges self-loops, multi-node cycles, and blocked downstream nodes without empty Stage 1 ghost columns", () => {
    const cyclicSpecs: SpecView[] = [
      makeSpec({
        id: "SELF-1",
        depends_on: ["SELF-1"],
        unmet_dependencies: ["SELF-1"],
        title: "Self-looping spec",
      }),
      makeSpec({
        id: "CYC-A",
        depends_on: ["CYC-B"],
        unmet_dependencies: ["CYC-B"],
        title: "Cycle node A",
      }),
      makeSpec({
        id: "CYC-B",
        depends_on: ["CYC-A"],
        unmet_dependencies: ["CYC-A"],
        title: "Cycle node B",
      }),
      makeSpec({
        id: "DOWN-C",
        depends_on: ["CYC-B"],
        unmet_dependencies: ["CYC-B"],
        title: "Downstream blocked by cycle",
      }),
    ];

    const { container } = render(
      <StacksDagView
        specs={cyclicSpecs}
        defaultBranch="main"
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    // Zero empty Stage 1 ghost column when every node is cyclic/cycle-blocked
    expect(screen.queryByText("Stage 1")).not.toBeInTheDocument();
    expect(screen.getByText("Cycle / Blocked")).toBeInTheDocument();
    expect(screen.getByText("Dependency cycle detected")).toBeInTheDocument();

    const selfNode = container.querySelector('[data-dag-node="SELF-1"]') as HTMLElement;
    const cycA = container.querySelector('[data-dag-node="CYC-A"]') as HTMLElement;
    const cycB = container.querySelector('[data-dag-node="CYC-B"]') as HTMLElement;
    const downC = container.querySelector('[data-dag-node="DOWN-C"]') as HTMLElement;

    expect(selfNode.getAttribute("data-cycle-state")).toBe("self-loop");
    expect(within(selfNode).getByText("Self-Loop Cycle")).toBeInTheDocument();

    expect(cycA.getAttribute("data-cycle-state")).toBe("cycle");
    expect(cycB.getAttribute("data-cycle-state")).toBe("cycle");
    expect(within(cycA).getByText("Dependency Cycle")).toBeInTheDocument();

    expect(downC.getAttribute("data-cycle-state")).toBe("cycle-blocked");
    expect(within(downC).getByText("Blocked by Cycle")).toBeInTheDocument();
  });

  it("plots acyclic multi-stage DAG cleanly in topological columns", () => {
    const acyclicSpecs: SpecView[] = [
      makeSpec({ id: "ROOT-1", title: "Root" }),
      makeSpec({ id: "MID-2", depends_on: ["ROOT-1"], title: "Middle" }),
      makeSpec({ id: "LEAF-3", depends_on: ["MID-2"], title: "Leaf" }),
    ];

    const { container } = render(
      <StacksDagView
        specs={acyclicSpecs}
        defaultBranch="main"
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    expect(screen.queryByText("Cycle / Blocked")).not.toBeInTheDocument();
    expect(screen.getByText("Stage 1")).toBeInTheDocument();
    expect(screen.getByText("Stage 2")).toBeInTheDocument();
    expect(screen.getByText("Stage 3")).toBeInTheDocument();

    const col0 = container.querySelector('[data-dag-depth="0"]') as HTMLElement;
    const col1 = container.querySelector('[data-dag-depth="1"]') as HTMLElement;
    const col2 = container.querySelector('[data-dag-depth="2"]') as HTMLElement;
    expect(within(col0).getByText("ROOT-1")).toBeInTheDocument();
    expect(within(col1).getByText("MID-2")).toBeInTheDocument();
    expect(within(col2).getByText("LEAF-3")).toBeInTheDocument();
  });
});

describe("SpecDrawer: live badge overlay, body preservation, revision refetch, and project isolation", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("merges live metadata onto fetched detail without overwriting fetched body and refetches on contract revision change", async () => {
    let fetchCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      fetchCount += 1;
      const proj = url.searchParams.get("project");
      const body =
        fetchCount === 1
          ? `## Goal\nOriginal body for ${proj}.\n`
          : `## Goal\nUpdated revision body for ${proj}.\n`;
      return {
        ok: true,
        status: 200,
        json: async () =>
          makeSpec({
            id: "FEAT-001",
            project_id: proj,
            status: "ready",
            body_markdown: body,
          }),
      } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);

    const alphaSpec = makeSpec({
      id: "FEAT-001",
      project_id: "alpha",
      status: "ready",
      body_markdown: "",
      updated_at: "2026-12-24T01:00:00Z",
    });

    const alphaRun: RunRecord = {
      id: "run-alpha",
      project_id: "alpha",
      spec_id: "FEAT-001",
      phase: "coding",
      branch_name: "fc/feat-1",
      target_branch: "main",
      autofix_round: 0,
      max_autofix_rounds: 2,
      pr_approved: false,
      coding_ms: 1000,
      review_ms: 0,
      autofix_ms: 0,
      verify_ms: 0,
      stage: "full",
      status_reason: "",
    };
    const betaRun: RunRecord = {
      ...alphaRun,
      id: "run-beta",
      project_id: "beta",
    };

    const { rerender } = render(
      <SpecDrawer
        spec={alphaSpec}
        runs={[alphaRun, betaRun]}
        allSpecs={[alphaSpec]}
        showProjectBadge
        onClose={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    // Wait for initial fetched body and verify only alpha's run is shown (no beta bleed)
    await waitFor(() => {
      expect(screen.getByText("Original body for alpha.")).toBeInTheDocument();
    });
    expect(screen.getByText("run-alpha")).toBeInTheDocument();
    expect(screen.queryByText("run-beta")).not.toBeInTheDocument();
    expect(fetchCount).toBe(1);

    // SSE list update arrives with compact empty body_markdown="" + live status/gate change
    rerender(
      <SpecDrawer
        spec={{
          ...alphaSpec,
          status: "needs_human",
          active_gate: "awaiting_pr_approval",
          gate_reason: "Live SSE gate update",
          body_markdown: "",
        }}
        runs={[alphaRun, betaRun]}
        allSpecs={[alphaSpec]}
        showProjectBadge
        onClose={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    // Live badge updates immediately AND fetched body_markdown is preserved without extra fetch
    expect(screen.getByText("Awaiting PR Approval")).toBeInTheDocument();
    expect(screen.getByText(/Live SSE gate update/)).toBeInTheDocument();
    expect(screen.getByText("Original body for alpha.")).toBeInTheDocument();
    expect(fetchCount).toBe(1);

    // Contract revision change (updated_at) triggers detail refetch
    rerender(
      <SpecDrawer
        spec={{
          ...alphaSpec,
          status: "needs_human",
          active_gate: "awaiting_pr_approval",
          updated_at: "2026-12-24T02:00:00Z",
          body_markdown: "",
        }}
        runs={[alphaRun, betaRun]}
        allSpecs={[alphaSpec]}
        showProjectBadge
        onClose={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(
        screen.getByText("Updated revision body for alpha."),
      ).toBeInTheDocument();
    });
    expect(fetchCount).toBe(2);

    // Switching to beta's same-ID FEAT-001 strictly isolates fetched detail and runs
    const betaSpec = makeSpec({
      id: "FEAT-001",
      project_id: "beta",
      status: "active",
      body_markdown: "",
      updated_at: "2026-12-24T02:00:00Z",
    });
    rerender(
      <SpecDrawer
        spec={betaSpec}
        runs={[alphaRun, betaRun]}
        allSpecs={[alphaSpec, betaSpec]}
        showProjectBadge
        onClose={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(
        screen.getByText("Updated revision body for beta."),
      ).toBeInTheDocument();
    });
    expect(screen.getByText("run-beta")).toBeInTheDocument();
    expect(screen.queryByText("run-alpha")).not.toBeInTheDocument();
  });
});

describe("RunsView error/retry and HarnessView cross-project commands", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("shows error state with Retry on run detail fetch failure and recovers on click", async () => {
    let attempt = 0;
    const run: RunRecord = {
      id: "run-retry-1",
      spec_id: "FIX-9",
      phase: "needs_human",
      branch_name: "fc/fix-9",
      target_branch: "main",
      autofix_round: 1,
      max_autofix_rounds: 3,
      pr_approved: false,
      coding_ms: 5000,
      review_ms: 2000,
      autofix_ms: 0,
      verify_ms: 0,
      stage: "full",
      status_reason: "Paused",
    };

    const detailPayload: RunDetail = {
      ...run,
      steps: [],
      findings: [
        {
          id: "f-null-delta",
          run_id: "run-retry-1",
          round_num: 0,
          severity: "major",
          category: "correctness",
          file_path: "forgecruise/api/app.py",
          line: 10,
          title: "历史无 delta 缺陷",
          detail: "Should render without fabricated fixed badge",
          delta: null,
          disposition: "active",
          disposition_reason: "",
          evidence_trace: "",
        },
      ],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        attempt += 1;
        if (attempt === 1) {
          return {
            ok: false,
            status: 503,
            json: async () => ({ detail: "temporary unavailable" }),
          } as Response;
        }
        return {
          ok: true,
          status: 200,
          json: async () => detailPayload,
        } as Response;
      }),
    );

    render(
      <RunsView
        runs={[run]}
        selectedRunId="run-retry-1"
        onSelectRun={vi.fn()}
        onSelectSpec={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Unable to load run details")).toBeInTheDocument();
    });
    expect(screen.getByText(/HTTP 503/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => {
      expect(screen.getByText("历史无 delta 缺陷")).toBeInTheDocument();
    });
    // Null delta is displayed honestly as unlabeled (never fabricated as Fixed)
    expect(screen.queryByText("Fixed in next round")).not.toBeInTheDocument();
    // Respects per-run max_autofix_rounds (3, not hardcoded 2)
    expect(screen.getAllByText("rounds 1/3").length).toBeGreaterThanOrEqual(1);
  });

  it("includes shell-quoted lesson.project_id on cross-project activate CLI and source_run_id navigation", () => {
    const onOpenRun = vi.fn();
    const onSelectSpec = vi.fn();
    const harness: HarnessSnapshot = {
      telemetry: {
        total_runs: 2,
        merged_runs: 1,
        active_runs: 0,
        needs_human_runs: 1,
        aborted_runs: 0,
        first_pass_review_rate: 0.5,
        avg_autofix_rounds: 1,
        human_intervention_rate: 0.5,
        findings_refuted_count: 0,
        false_positive_filter_rate: 0,
        blocking_findings_evaluated_count: 1,
        human_intervened_runs_count: 1,
        reviewed_runs_count: 2,
        scope_downgraded_findings_count: 0,
      },
      clusters: [
        {
          cluster_key: "gate:path_boundary_violation",
          category: "boundary",
          count: 1,
          project_id: "proj-alpha",
          affected_specs: ["FIX-10"],
          sample_title: "Boundary error",
          sample_reason: "Touched protected path",
        },
      ],
      suggestions: [],
      lessons: [
        {
          id: "LES-009",
          project_id: "proj with space",
          title: "Quote project ids cleanly",
          status: "candidate",
          cue: "Cross-project CLI copy",
          guidance: "Pass -p with shell quoting.",
          counterexample: "",
          source_run_id: "run-cross-9",
        },
      ],
    };

    render(
      <HarnessView
        harness={harness}
        activeProject={null}
        onSelectSpec={onSelectSpec}
        onOpenRun={onOpenRun}
      />,
    );

    expect(
      screen.getByText(
        "forgecruise lesson activate LES-009 -p 'proj with space'",
      ),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: "Open source run run-cross-9" }),
    );
    expect(onOpenRun).toHaveBeenCalledWith("run-cross-9", "proj with space");

    fireEvent.click(screen.getByRole("button", { name: "FIX-10" }));
    expect(onSelectSpec).toHaveBeenCalledWith("FIX-10", "proj-alpha");
  });
});

describe("Boundary governance & integrity telemetry across SpecDrawer, SpecsView, RunsView, and HarnessView", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders waivable local, non-waivable, and remote-host boundary_pause states in SpecDrawer and SpecsView", async () => {
    const fullSha = "1111222233334444555566667777888899990000";
    const waivableSpec = makeSpec({
      id: "FEAT-027",
      status: "needs_human",
      active_gate: "path_boundary_violation",
      needs_you: true,
      gate_reason: "Diff touched protected path outside authorized_protected_paths.",
      suggested_cli: `forgecruise run approve-boundary FEAT-027 --run-id run-101 --sha ${fullSha}`,
      boundary_pause: {
        remote_owned: false,
        run_id: "run-101",
        head_sha: fullSha,
        executor_host: "workstation-local",
        waivable: true,
        nonwaivable_reasons: [],
        offending_paths: [
          ".github/workflows/ci.yml",
          "tests/unit/test_guard.py",
          "forgecruise/workspace.py",
          "docs/overview.md",
        ],
        offending_count: 7,
        has_active_approval: false,
      },
    });

    const nonWaivableSpec = makeSpec({
      id: "FIX-028",
      status: "needs_human",
      active_gate: "path_boundary_violation",
      needs_you: true,
      gate_reason: "Non-waivable integrity failure.",
      suggested_cli: "forgecruise run retry FIX-028",
      handoff_stage: "dispatch",
      handoff_state: "needs_human",
      executor_host: "workstation-local",
      handoff: {
        schema_version: "v1",
        project_id: "forgecruise",
        spec_id: "FIX-028",
        spec_sha: "def",
        stage: "dispatch",
        state: "needs_human",
        executor_host: "workstation-local",
        head_sha: fullSha,
        gate: "path_boundary_violation",
        reason: "Non-waivable integrity failure.",
        error_excerpt: "",
        coding_ms: 1000,
        local_review_ms: 0,
        dispatch_rounds: 0,
      },
      boundary_pause: {
        remote_owned: false,
        run_id: "run-102",
        head_sha: fullSha,
        executor_host: "workstation-local",
        waivable: false,
        nonwaivable_reasons: [
          "spec_tampered",
          "symlink_escape",
          "untrusted_ignored_input",
        ],
        offending_paths: ["specs/active/FIX-028/spec.md"],
        offending_count: 1,
        has_active_approval: false,
      },
    });

    const remoteHostSpec = makeSpec({
      id: "FEAT-029",
      status: "needs_human",
      active_gate: "path_boundary_violation",
      needs_you: true,
      gate_reason: "Paused on remote laptop.",
      suggested_cli: "forgecruise run retry FEAT-029",
      handoff_stage: "dispatch",
      handoff_state: "needs_human",
      executor_host: "laptop-alice",
      handoff: {
        schema_version: "v1",
        project_id: "forgecruise",
        spec_id: "FEAT-029",
        spec_sha: "abc",
        stage: "dispatch",
        state: "needs_human",
        executor_host: "laptop-alice",
        gate: "path_boundary_violation",
        reason: "Remote Gate #2 pause",
        error_excerpt: "",
        coding_ms: 1000,
        local_review_ms: 0,
        dispatch_rounds: 0,
      },
      boundary_pause: {
        remote_owned: true,
        run_id: "",
        head_sha: fullSha,
        executor_host: "laptop-alice",
        waivable: false,
        nonwaivable_reasons: ["missing_boundary_evidence"],
        offending_paths: [],
        offending_count: 0,
        has_active_approval: false,
      },
    });

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(String(input), "http://localhost");
        const matched =
          url.pathname.endsWith("/FIX-028")
            ? nonWaivableSpec
            : url.pathname.endsWith("/FEAT-029")
              ? remoteHostSpec
              : waivableSpec;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            ...matched,
            body_markdown: `## Goal\nLoaded ${matched.id}\n`,
          }),
        } as Response;
      }),
    );

    // 1. Waivable local pause in SpecDrawer
    const { rerender } = render(
      <SpecDrawer
        spec={waivableSpec}
        runs={[]}
        allSpecs={[waivableSpec, nonWaivableSpec, remoteHostSpec]}
        onClose={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Loaded FEAT-027")).toBeInTheDocument();
    });
    const pausePanel = screen.getByTestId("boundary-pause-panel");
    expect(within(pausePanel).getByText("Local host · workstation-local")).toBeInTheDocument();
    expect(within(pausePanel).getByText("Waivable · Local Actionable")).toBeInTheDocument();
    expect(within(pausePanel).getByText(".github/workflows/ci.yml")).toBeInTheDocument();
    expect(within(pausePanel).getByTestId("boundary-offending-overflow")).toHaveTextContent("+3 more");
    expect(
      screen.getByText(
        `forgecruise run approve-boundary FEAT-027 --run-id run-101 --sha ${fullSha}`,
      ),
    ).toBeInTheDocument();

    // 2. Local non-waivable pause (even with handoff envelope published) in SpecDrawer
    expect(isRemoteBoundaryPause(waivableSpec.boundary_pause!)).toBe(false);
    expect(isRemoteBoundaryPause(nonWaivableSpec.boundary_pause!)).toBe(false);
    expect(isRemoteBoundaryPause(remoteHostSpec.boundary_pause!)).toBe(true);
    expect(isRemoteBoundaryPause({ ...waivableSpec.boundary_pause!, remote_owned: true })).toBe(true);
    expect(isRemoteBoundaryPause({ ...remoteHostSpec.boundary_pause!, remote_owned: false })).toBe(false);

    rerender(
      <SpecDrawer
        spec={nonWaivableSpec}
        runs={[]}
        allSpecs={[waivableSpec, nonWaivableSpec, remoteHostSpec]}
        onClose={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Loaded FIX-028")).toBeInTheDocument();
    });
    const nonWaivablePanel = screen.getByTestId("boundary-pause-panel");
    expect(within(nonWaivablePanel).getByText("Local host · workstation-local")).toBeInTheDocument();
    expect(within(nonWaivablePanel).queryByText(/Remote host/i)).not.toBeInTheDocument();
    expect(within(nonWaivablePanel).getByText("Non-waivable")).toBeInTheDocument();
    expect(within(nonWaivablePanel).queryByText("Remote-Only Approval")).not.toBeInTheDocument();
    expect(within(nonWaivablePanel).queryByText(/owner-host-only/i)).not.toBeInTheDocument();
    expect(within(nonWaivablePanel).getByText("spec_tampered")).toBeInTheDocument();
    expect(within(nonWaivablePanel).getByText("symlink_escape")).toBeInTheDocument();
    expect(within(nonWaivablePanel).getByText("untrusted_ignored_input")).toBeInTheDocument();
    expect(screen.getByText("forgecruise run retry FIX-028")).toBeInTheDocument();

    // 3. Remote-host pause in SpecDrawer
    rerender(
      <SpecDrawer
        spec={remoteHostSpec}
        runs={[]}
        allSpecs={[waivableSpec, nonWaivableSpec, remoteHostSpec]}
        onClose={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Loaded FEAT-029")).toBeInTheDocument();
    });

    const remotePanel = screen.getByTestId("boundary-pause-panel");
    expect(within(remotePanel).getByText("Remote host · laptop-alice")).toBeInTheDocument();
    expect(within(remotePanel).getByText("Remote-Only Approval")).toBeInTheDocument();
    expect(within(remotePanel).getByText("missing_boundary_evidence")).toBeInTheDocument();
    expect(within(remotePanel).getByText(/owner-host-only/i)).toBeInTheDocument();
    expect(screen.getByText("forgecruise run retry FEAT-029")).toBeInTheDocument();

    // 4. Compact summary in SpecsView Needs You cards (caps offending paths at 3 + overflow)
    render(
      <SpecsView
        specs={[waivableSpec, nonWaivableSpec, remoteHostSpec]}
        runs={[]}
        partition="active"
        viewMode="table"
        statusFilter=""
        branchFilter=""
        kindFilter=""
        ownerFilter=""
        ownerOptions={[]}
        searchQuery=""
        onPartitionChange={vi.fn()}
        onViewModeChange={vi.fn()}
        onStatusFilterChange={vi.fn()}
        onBranchFilterChange={vi.fn()}
        onKindFilterChange={vi.fn()}
        onOwnerFilterChange={vi.fn()}
        onSearchQueryChange={vi.fn()}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    const needsYouSection = screen.getByLabelText("Needs You gates");
    expect(within(needsYouSection).getByText("Waivable · Local Actionable")).toBeInTheDocument();
    expect(within(needsYouSection).getByText("Non-waivable")).toBeInTheDocument();
    expect(within(needsYouSection).getByText("Remote-Only Approval")).toBeInTheDocument();
    expect(within(needsYouSection).getAllByText("Local host · workstation-local")).toHaveLength(2);
    expect(within(needsYouSection).getByText("Remote host · laptop-alice")).toBeInTheDocument();
    expect(within(needsYouSection).getByText("+4 more")).toBeInTheDocument();
  });

  it("renders detected vs audited boundary telemetry, current vs historical approvals, stale Gate #2 clearing, and styled finding categories in RunsView", async () => {
    const baseSha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const approvedSha = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const newerSha = "cccccccccccccccccccccccccccccccccccccccc";

    const detectedRun: RunRecord = {
      id: "run-detected",
      spec_id: "FEAT-027",
      phase: "in_review",
      branch_name: "fc/feat-027",
      target_branch: "main",
      base_sha: baseSha,
      head_sha: approvedSha,
      autofix_round: 0,
      max_autofix_rounds: 2,
      pr_approved: false,
      coding_ms: 1200,
      review_ms: 0,
      autofix_ms: 0,
      verify_ms: 0,
      stage: "full",
      // Stale Gate #2 hints should be cleared once phase !== needs_human
      needs_human_gate: "path_boundary_violation",
      status_reason: "Resumed in review after boundary approval",
      suggested_cli: `forgecruise run approve-boundary FEAT-027 --run-id run-detected --sha ${approvedSha}`,
      boundary_check: {
        passed: true,
        reason: "",
        audited_by_review: false,
        waivable: false,
        verification_control_files: ["pytest.ini"],
        modified_or_deleted_test_files: ["tests/unit/test_auth.py"],
        advisory_outside_allowed: ["docs/architecture.md"],
        diff_stats: {
          files_changed: 30,
          insertions: 1400,
          deletions: 120,
          binary_files: 2,
          exceeds_budget: true,
          max_files_warning: 25,
          max_lines_warning: 1200,
        },
      },
      boundary_approval: {
        run_id: "run-detected",
        base_sha: baseSha,
        head_sha: approvedSha,
        spec_sha: "specsha1",
        policy_digest: "policydigest1",
        approved_entries: [{ path: "pytest.ini" }],
      },
    };

    for (const phase of ["merged", "aborted", "needs_human"] as const) {
      expect(classifyBoundaryApproval({ ...detectedRun, phase })?.kind).toBe("historical");
    }
    expect(classifyBoundaryApproval({
      ...detectedRun,
      boundary_check: { ...detectedRun.boundary_check!, passed: false },
    })?.kind).toBe("historical");

    const activeDescendantRun: RunRecord = {
      ...detectedRun,
      id: "run-descendant",
      phase: "verifying",
      head_sha: newerSha,
      needs_human_gate: null,
      suggested_cli: null,
      boundary_check: {
        ...detectedRun.boundary_check!,
        audited_by_review: true,
      },
      boundary_approval: {
        ...detectedRun.boundary_approval!,
        run_id: "run-descendant",
        head_sha: approvedSha,
      },
    };

    const auditedHistoricalRun: RunRecord = {
      ...detectedRun,
      id: "run-audited",
      phase: "merged",
      head_sha: newerSha,
      needs_human_gate: null,
      suggested_cli: null,
      boundary_check: {
        ...detectedRun.boundary_check!,
        audited_by_review: true,
      },
      boundary_approval: {
        ...detectedRun.boundary_approval!,
        run_id: "run-audited",
        head_sha: approvedSha,
      },
    };

    const findings: RunDetail["findings"] = [
      {
        id: "f-ti",
        run_id: "run-audited",
        round_num: 0,
        severity: "major",
        category: "test_integrity",
        file_path: "tests/unit/test_auth.py",
        line: 14,
        title: "Weakened assertion in test_auth",
        detail: "Removed status code assertion.",
        delta: "new",
        disposition: "active",
        disposition_reason: "",
        evidence_trace: "",
      },
      {
        id: "f-sd",
        run_id: "run-audited",
        round_num: 0,
        severity: "minor",
        category: "scope_drift",
        file_path: "docs/architecture.md",
        line: 8,
        title: "Unrequested doc rewrite",
        detail: "Edited unrelated section outside allowed_paths.",
        delta: "open",
        disposition: "active",
        disposition_reason: "",
        evidence_trace: "",
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(String(input), "http://localhost");
        let payload: RunDetail;
        if (url.pathname.endsWith("/run-audited")) {
          payload = { ...auditedHistoricalRun, steps: [], findings };
        } else if (url.pathname.endsWith("/run-descendant")) {
          payload = { ...activeDescendantRun, steps: [], findings: [] };
        } else {
          payload = { ...detectedRun, steps: [], findings: [] };
        }
        return {
          ok: true,
          status: 200,
          json: async () => payload,
        } as Response;
      }),
    );

    const { rerender } = render(
      <RunsView
        runs={[detectedRun, activeDescendantRun, auditedHistoricalRun]}
        selectedRunId="run-detected"
        onSelectRun={vi.fn()}
        onSelectSpec={vi.fn()}
      />,
    );

    // 1. Detected (not yet audited) + Current Active Grant + Budget Warning + Stale Gate #2 cleared
    const telemetry = await screen.findByTestId("boundary-integrity-telemetry");
    expect(within(telemetry).getByText("Detected (Not Yet Audited)")).toBeInTheDocument();
    expect(within(telemetry).getByText("Current Active Grant")).toBeInTheDocument();
    expect(within(telemetry).getByTestId("diff-budget-warning")).toHaveTextContent("Budget Warning");
    expect(within(telemetry).getByText(/30 files · \+1400 \/ -120 · 2 bin/)).toBeInTheDocument();
    expect(within(telemetry).getByText(/Verification control \(1\) · Detected/)).toBeInTheDocument();
    expect(within(telemetry).getByText(/Modified\/deleted tests \(1\) · Detected/)).toBeInTheDocument();
    expect(within(telemetry).getByText(/Advisory outside allowed \(1\) · Detected/)).toBeInTheDocument();
    // Stale Gate #2 badge & approve-boundary CLI cleared once resumed
    expect(screen.queryByText("Path Boundary Violation")).not.toBeInTheDocument();
    expect(screen.queryByText(/approve-boundary/)).not.toBeInTheDocument();

    // 2. Active descendant grant while run is live in verifying
    rerender(
      <RunsView
        runs={[detectedRun, activeDescendantRun, auditedHistoricalRun]}
        selectedRunId="run-descendant"
        onSelectRun={vi.fn()}
        onSelectSpec={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Current Active Grant (Descendant)")).toBeInTheDocument();
    });

    // 3. Audited by 0-Lesson Review + Historical Approval + styled test_integrity & scope_drift findings
    rerender(
      <RunsView
        runs={[detectedRun, activeDescendantRun, auditedHistoricalRun]}
        selectedRunId="run-audited"
        onSelectRun={vi.fn()}
        onSelectSpec={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Audited by 0-Lesson Review")).toBeInTheDocument();
    });
    const auditedTelemetry = screen.getByTestId("boundary-integrity-telemetry");
    expect(within(auditedTelemetry).getByText("Historical Approval")).toBeInTheDocument();
    expect(within(auditedTelemetry).getByText(/Verification control \(1\) · Audited/)).toBeInTheDocument();
    expect(within(auditedTelemetry).getByText(/Modified\/deleted tests \(1\) · Audited/)).toBeInTheDocument();

    const tiBadge = screen.getByText("test_integrity").closest("span");
    const sdBadge = screen.getByText("scope_drift").closest("span");
    expect(tiBadge).toHaveClass("fc-pill-rose");
    expect(sdBadge).toHaveClass("fc-pill-amber");
  });

  it("displays OverviewResponse mixed policy badges and styled test_integrity/scope_drift clusters with quoted CLI in HarnessView", () => {
    const overview: OverviewResponse = {
      project_name: "multi-ws",
      default_branch: "multi",
      protected_branches: ["main"],
      protected_paths: [".github/", ".forgecruise/"],
      runner: "codex",
      host: "github",
      max_concurrent_runs: 2,
      max_autofix_rounds: 2,
      counts_by_status: {},
      needs_you_count: 0,
      active_runs_count: 0,
      active_lessons_count: 0,
      latest_event_id: 1,
      default_dispatch_mode: "any",
      handoff_mode: "none",
      pr_creation_mode: "local_bot",
      runtime_status: "ok",
      worker_role: "all",
      workspace_mode: "multi_project",
      allowed_paths_mode: "mixed",
      test_integrity_mode: "mixed",
    };

    const harness: HarnessSnapshot = {
      telemetry: {
        total_runs: 3,
        merged_runs: 2,
        active_runs: 0,
        needs_human_runs: 1,
        aborted_runs: 0,
        first_pass_review_rate: 0.67,
        avg_autofix_rounds: 1,
        human_intervention_rate: 0.33,
        findings_refuted_count: 0,
        false_positive_filter_rate: 0,
        blocking_findings_evaluated_count: 2,
        human_intervened_runs_count: 1,
        reviewed_runs_count: 3,
        scope_downgraded_findings_count: 0,
      },
      clusters: [
        {
          cluster_key: "review:test_integrity",
          category: "test_integrity",
          count: 2,
          project_id: "team app",
          affected_specs: ["FIX-021"],
          sample_title: "Weakened test assertion",
          sample_reason: "Deleted failure check in test_api.py",
        },
        {
          cluster_key: "review:scope_drift",
          category: "scope_drift",
          count: 1,
          project_id: null,
          affected_specs: [],
          sample_title: "Advisory edits outside allowed_paths",
          sample_reason: "Edited unrelated docs module",
        },
      ],
      suggestions: [],
      lessons: [],
    };

    render(
      <HarnessView
        harness={harness}
        overview={overview}
        onSelectSpec={vi.fn()}
        onOpenRun={vi.fn()}
      />,
    );

    const policyStrip = screen.getByTestId("harness-policy-badges");
    expect(within(policyStrip).getByText("allowed_paths_mode: mixed")).toHaveClass("fc-pill-amber");
    expect(within(policyStrip).getByText("test_integrity_mode: mixed")).toHaveClass("fc-pill-amber");

    const tiCluster = document.querySelector('[data-failure-cluster="review:test_integrity"]') as HTMLElement;
    expect(within(tiCluster).getByText("test_integrity").closest("span")).toHaveClass("fc-pill-rose");
    expect(
      within(tiCluster).getByText("forgecruise spec show FIX-021 -p 'team app'"),
    ).toBeInTheDocument();

    const sdCluster = document.querySelector('[data-failure-cluster="review:scope_drift"]') as HTMLElement;
    expect(within(sdCluster).getByText("scope_drift").closest("span")).toHaveClass("fc-pill-amber");
    expect(within(sdCluster).getByText("forgecruise harness diagnose")).toBeInTheDocument();
  });

  it("falls back to activeProject when latest_evidence.project_id is absent and reveals additional evidence items on expand", () => {
    const onOpenRun = vi.fn();
    const harness: HarnessSnapshot = {
      telemetry: {
        total_runs: 4,
        merged_runs: 2,
        active_runs: 0,
        needs_human_runs: 2,
        aborted_runs: 0,
        first_pass_review_rate: 0.5,
        avg_autofix_rounds: 1,
        human_intervention_rate: 0.5,
        findings_refuted_count: 0,
        false_positive_filter_rate: 0,
        blocking_findings_evaluated_count: 0,
        human_intervened_runs_count: 2,
        reviewed_runs_count: 4,
        scope_downgraded_findings_count: 0,
      },
      clusters: [
        {
          cluster_key: "step:merge:merge_conflict",
          category: "merge",
          count: 2,
          affected_deliveries: 2,
          merged_deliveries: 2,
          measured_ms: 12_000,
          measured_count: 1,
          affected_specs: ["FEAT-050", "FEAT-051"],
          sample_title: "Merge conflict during trial merge",
          sample_reason: "Trial merge conflicted with main.",
          latest_evidence: [
            {
              project_id: null,
              spec_id: "FEAT-051",
              run_id: "run-latest-51",
              step_id: "step-m-2",
              step_kind: "merge",
              outcome_code: "merge_conflict",
              round_num: 0,
              summary: "Conflict on forgecruise/engine/merge_queue.py",
              excerpt: "CONFLICT (content): Merge conflict in merge_queue.py",
              duration_ms: 12_000,
              duration_measured: true,
              occurred_at: "2026-12-26T07:05:00Z",
            },
            {
              project_id: "explicit-proj",
              spec_id: "FEAT-050",
              run_id: "run-older-50",
              step_id: "step-m-1",
              step_kind: "merge",
              outcome_code: "merge_conflict",
              round_num: 0,
              summary: "Earlier merge conflict",
              excerpt: "CONFLICT (content): Merge conflict in store.py",
              duration_ms: 0,
              duration_measured: false,
              occurred_at: "2026-12-26T06:00:00Z",
            },
          ],
        },
      ],
      suggestions: [],
      lessons: [],
    };

    render(
      <HarnessView
        harness={harness}
        activeProject="scoped-proj"
        onSelectSpec={vi.fn()}
        onOpenRun={onOpenRun}
      />,
    );

    const cluster = document.querySelector(
      '[data-failure-cluster="step:merge:merge_conflict"]',
    ) as HTMLElement;

    expect(
      within(cluster).getByText("Later merged: 2/2 deliveries (100%)"),
    ).toHaveClass("fc-pill-emerald");
    expect(
      within(cluster).getByText("Effort: 12s (1 measured step)"),
    ).toBeInTheDocument();

    // First evidence item visible by default; falls back to activeProject="scoped-proj"
    fireEvent.click(
      within(cluster).getByRole("button", {
        name: "Inspect failing attempt run-latest-51",
      }),
    );
    expect(onOpenRun).toHaveBeenCalledWith("run-latest-51", "scoped-proj");

    // Second evidence item is hidden until expanded, then preserves explicit project_id
    expect(
      within(cluster).queryByRole("button", {
        name: "Inspect failing attempt run-older-50",
      }),
    ).not.toBeInTheDocument();

    fireEvent.click(
      within(cluster).getByRole("button", {
        name: "Show 1 more failing attempt",
      }),
    );

    const olderBtn = within(cluster).getByRole("button", {
      name: "Inspect failing attempt run-older-50",
    });
    fireEvent.click(olderBtn);
    expect(onOpenRun).toHaveBeenCalledWith("run-older-50", "explicit-proj");
  });
});
