import type { StrategyInfo } from "@/services/prompt-studio"

export const ACCEPTED_OPTIMIZATION_STRATEGIES = [
  "iterative",
  "mipro",
  "bootstrap",
  "mcts"
] as const

export const defaultOptimizationStrategies: StrategyInfo[] = [
  {
    name: "iterative",
    display_name: "Iterative",
    description: "Iteratively refine the prompt based on evaluation feedback.",
    supported_params: ["max_iterations", "learning_rate"],
    default_params: { max_iterations: 10 },
    requires_test_cases: true,
    supports_early_stopping: true
  },
  {
    name: "mipro",
    display_name: "MIPRO (Advanced Optimizer)",
    description:
      "Systematically rewrites instructions across multiple rounds to find the best-performing version. Good for complex prompts.",
    supported_params: ["max_iterations"],
    default_params: { max_iterations: 5 },
    requires_test_cases: true,
    supports_early_stopping: true
  },
  {
    name: "bootstrap",
    display_name: "Bootstrap (Auto-generate examples)",
    description:
      "Automatically generates example input/output pairs from your test cases to improve the prompt. Fast and simple.",
    supported_params: ["max_iterations"],
    default_params: { max_iterations: 3 },
    requires_test_cases: true,
    supports_early_stopping: false
  },
  {
    name: "mcts",
    display_name: "MCTS (Canary)",
    description:
      "Monte Carlo Tree Search over prompt edits with rollout evaluation. Requires server canary opt-in.",
    supported_params: ["max_iterations", "exploration_weight", "branching_factor"],
    default_params: { max_iterations: 10 },
    requires_test_cases: true,
    supports_early_stopping: true
  }
]

const STRATEGY_LABELS: Record<string, string> = {
  iterative: "Iterative",
  mipro: "MIPRO",
  bootstrap: "Bootstrap",
  mcts: "MCTS (Canary)",
  // Historical read-only display fallbacks for older saved optimization runs
  genetic: "Genetic (Legacy)",
  beam_search: "Beam Search (Legacy)",
  random_search: "Random Search (Legacy)",
  simulated_annealing: "Simulated Annealing (Legacy)",
  hill_climbing: "Hill Climbing (Legacy)",
  hyperparameter: "Hyperparameter (Legacy)"
}

export const getOptimizationStrategyLabel = (strategy: string): string =>
  STRATEGY_LABELS[strategy] ?? strategy

export const isAcceptedOptimizationStrategy = (strategy: string): boolean =>
  (ACCEPTED_OPTIMIZATION_STRATEGIES as readonly string[]).includes(strategy)
