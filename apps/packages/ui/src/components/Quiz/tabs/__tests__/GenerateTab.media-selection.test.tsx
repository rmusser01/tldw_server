import React from "react";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { GenerateTab } from "../GenerateTab";
import { useGenerateQuizMutation } from "../../hooks";
import { DEFAULT_SCHEDULER_SETTINGS_ENVELOPE } from "@/components/Flashcards/utils/scheduler-settings";
import { tldwClient } from "@/services/tldw";
import {
  expectInsideDesignSystemAlert,
  expectInsideDesignSystemAlertAsync,
} from "@/test-utils/designSystemAlert";
import {
  createDeck,
  createFlashcard,
  generateFlashcards,
  listDecks,
  listFlashcards,
} from "@/services/flashcards";
import {
  QUIZ_GENERATION_PROFILES,
  listQuizGenerationProfiles,
  type QuestionBase,
  type QuestionCreate,
  type QuestionUpdate,
  type QuizImportQuestion,
} from "@/services/quizzes";
import { advancedQuizFixtureMatrix } from "./advancedQuizFixtureMatrix";

const navigationMocks = {
  navigate: vi.fn(),
};

const interpolate = (
  template: string,
  values: Record<string, unknown> | undefined,
) => {
  return template.replace(/\{\{\s*([^\s}]+)\s*\}\}/g, (_, key: string) => {
    const value = values?.[key];
    return value == null ? "" : String(value);
  });
};

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string;
            [key: string]: unknown;
          },
    ) => {
      if (typeof defaultValueOrOptions === "string")
        return defaultValueOrOptions;
      const defaultValue = defaultValueOrOptions?.defaultValue;
      if (typeof defaultValue === "string") {
        return interpolate(defaultValue, defaultValueOrOptions);
      }
      return key;
    },
  }),
}));

vi.mock("../../hooks", () => ({
  useGenerateQuizMutation: vi.fn(),
}));

vi.mock("@/services/quizzes", async () => {
  const actual = await vi.importActual<typeof import("@/services/quizzes")>(
    "@/services/quizzes",
  );
  return {
    ...actual,
    listQuizGenerationProfiles: vi.fn(),
  };
});

vi.mock("react-router-dom", () => ({
  useNavigate: () => navigationMocks.navigate,
}));

vi.mock("@/services/tldw", () => ({
  tldwClient: {
    listMedia: vi.fn(),
    searchMedia: vi.fn(),
    getMediaDetails: vi.fn(),
    listNotes: vi.fn(),
    searchNotes: vi.fn(),
  },
}));

vi.mock("@/services/flashcards", () => ({
  generateFlashcards: vi.fn(),
  createDeck: vi.fn(),
  createFlashcard: vi.fn(),
  listDecks: vi.fn(),
  listFlashcards: vi.fn(),
}));

if (!(globalThis as any).ResizeObserver) {
  (globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

describe("GenerateTab scalable media selection and generation flow", () => {
  const emptyMediaPage = { items: [], pagination: { total_items: 0 } };

  const renderWithQueryClient = ({
    onNavigateToTake,
    onNavigateToManage,
  }: {
    onNavigateToTake?: (intent?: any) => void;
    onNavigateToManage?: () => void;
  } = {}) => {
    const queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    return render(
      <QueryClientProvider client={queryClient}>
        <GenerateTab
          onNavigateToTake={onNavigateToTake ?? (() => {})}
          onNavigateToManage={onNavigateToManage}
        />
      </QueryClientProvider>,
    );
  };

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    window.localStorage.setItem("tldwConfig", JSON.stringify({ serverUrl: "https://quiz.test", authMode: "multi-user", accessToken: `test.${btoa(JSON.stringify({ sub: "1" }))}.signature` }));
    let tail = Promise.resolve();
    const locks = { request: (_name: string, work: () => unknown) => { const next = tail.then(work); tail = next.then(() => undefined, () => undefined); return next } };
    vi.stubGlobal("navigator", new Proxy(window.navigator, { get: (target, key) => key === "locks" ? locks : Reflect.get(target, key, target) }));
    navigationMocks.navigate.mockReset();

    vi.mocked(tldwClient.getMediaDetails).mockResolvedValue({} as any);
    vi.mocked(tldwClient.listNotes).mockResolvedValue({ items: [] } as any);
    vi.mocked(tldwClient.searchNotes).mockResolvedValue({ items: [] } as any);
    vi.mocked(generateFlashcards).mockResolvedValue({
      flashcards: [],
      count: 0,
    } as any);
    vi.mocked(listDecks).mockResolvedValue([] as any);
    vi.mocked(listFlashcards).mockResolvedValue({ items: [], count: 0 } as any);
    vi.mocked(createDeck).mockResolvedValue({
      id: 100,
      name: "Generated Deck",
    } as any);
    vi.mocked(createFlashcard).mockResolvedValue({
      uuid: "card-1",
    } as any);
    vi.mocked(listQuizGenerationProfiles).mockResolvedValue(
      QUIZ_GENERATION_PROFILES,
    );

    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync: vi.fn(async () => ({
        quiz: { id: 1, name: "Generated Quiz" },
        questions: [{ id: 1 }],
      })),
      isPending: false,
    } as any);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("keeps available fallback profiles aligned with shared contract fixtures", () => {
    const availableProfiles = QUIZ_GENERATION_PROFILES.filter(
      (profile) => profile.status === "available",
    );
    const fallbackProfileIds = availableProfiles
      .map((profile) => profile.id)
      .sort();
    const fixtureProfileIds = Object.keys(
      advancedQuizFixtureMatrix.profiles,
    ).sort();

    expect(advancedQuizFixtureMatrix.schema_version).toBe(1);
    expect(fixtureProfileIds).toEqual(fallbackProfileIds);
    for (const profile of availableProfiles) {
      const fixture = advancedQuizFixtureMatrix.profiles[profile.id];
      expect(fixture.catalog).toEqual(profile);
      expect(
        fixture.request.generation_profile,
      ).toBe(profile.id);
      expect(fixture.output.output_kind).toBe(profile.output_kind);
    }

    const malformedCases = advancedQuizFixtureMatrix.malformed_output_cases;
    expect(new Set(malformedCases.map((fixture) => fixture.profile))).toEqual(
      new Set(fallbackProfileIds),
    );
    expect(malformedCases.map((fixture) => fixture.id)).toEqual(
      expect.arrayContaining([
        "question_count_mismatch",
        "invalid_citation",
        "best_of_five_wrong_option_count",
        "best_of_five_too_many_options",
        "best_of_five_invalid_answer",
        "best_of_five_ambiguous_answer",
        "best_of_five_duplicate_answer_label",
        "best_of_five_non_multiple_choice",
        "emq_incomplete_group",
        "emq_inconsistent_option_bank",
        "assertion_reasoning_missing_reason",
        "assertion_reasoning_invalid_answer",
        "assertion_reasoning_noncanonical_options",
        "assertion_reasoning_unlabeled_question_text",
        "reserved_tag_leakage",
        "osce_missing_rubric",
      ]),
    );
    for (const fixture of malformedCases) {
      expect(fallbackProfileIds).toContain(fixture.profile);
      expect([
        "normalize_reject",
        "normalize_expect",
        "assertion_schema_reject",
        "planned_reject",
        "provenance_reject",
        "osce_schema_reject",
      ]).toContain(fixture.mode);
      expect(
        Object.values(fixture.output).some(
          (value) => Array.isArray(value) && value.length > 0,
        ),
      ).toBe(true);
      if (fixture.mode.endsWith("_reject")) {
        expect(fixture.error).toEqual(expect.any(String));
      }
      if (fixture.mode === "normalize_expect") {
        expect(Object.keys(fixture.expected ?? {})).not.toHaveLength(0);
      }
      if (fixture.mode === "planned_reject") {
        expect(fixture.question_plan).not.toHaveLength(0);
      }
      if (fixture.mode === "provenance_reject") {
        expect(fixture.selected_sources).not.toHaveLength(0);
      }
    }
  });

  it("loads media in pages and keeps selection stable while loading more", async () => {
    vi.mocked(tldwClient.listMedia)
      .mockResolvedValueOnce({
        items: [
          { id: 1, title: "Doc 1", type: "pdf" },
          { id: 2, title: "Doc 2", type: "pdf" },
        ],
        pagination: { total_items: 3 },
      } as any)
      .mockResolvedValueOnce({
        items: [{ id: 3, title: "Doc 3", type: "pdf" }],
        pagination: { total_items: 3 },
      } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(
        screen.getByText("Showing 2 of 3 media items"),
      ).toBeInTheDocument();
    });

    const combobox = screen.getAllByRole("combobox")[0];
    fireEvent.mouseDown(combobox);
    fireEvent.click(await screen.findByText("Doc 1 (pdf)"));

    const generateButton = screen.getByRole("button", {
      name: /Generate Quiz/i,
    });
    expect(generateButton).not.toBeDisabled();

    fireEvent.click(screen.getByTestId("generate-media-load-more"));

    await waitFor(() => {
      expect(screen.getByText("3 media items available")).toBeInTheDocument();
    });

    expect(generateButton).not.toBeDisabled();
    expect(tldwClient.listMedia).toHaveBeenNthCalledWith(1, {
      page: 1,
      results_per_page: 50,
    });
    expect(tldwClient.listMedia).toHaveBeenNthCalledWith(2, {
      page: 2,
      results_per_page: 50,
    });
  }, 20000);

  it("keeps the empty media alert and its Media Library link accessible", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue(emptyMediaPage);

    renderWithQueryClient();

    const alert = await expectInsideDesignSystemAlertAsync("No media content found");
    expect(alert).toHaveAttribute("role", "alert");
    expect(within(alert).getByRole("link", { name: "Media Library" })).toHaveAttribute(
      "href",
      "/media",
    );
  });

  it.each([
    ["Failed to load media library", tldwClient.listMedia],
    ["Failed to load notes", tldwClient.listNotes],
    ["Failed to load flashcard decks", listDecks],
  ] as const)("retries the affected request after %s", async (title, load) => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue(emptyMediaPage);
    vi.mocked(load).mockRejectedValueOnce(new Error("Source unavailable"));

    renderWithQueryClient();

    const alert = await expectInsideDesignSystemAlertAsync(title);
    expect(alert).toHaveAttribute("role", "alert");
    fireEvent.click(within(alert).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(alert).not.toBeInTheDocument());
    expect(load).toHaveBeenCalledTimes(2);
  });

  it("retries loading flashcards from the selected deck after a warning", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue(emptyMediaPage);
    vi.mocked(listDecks).mockResolvedValue([{
      id: 20,
      name: "Deck One",
      review_prompt_side: "front",
      deleted: false,
      client_id: "test",
      version: 1,
      scheduler_type: "sm2_plus",
      scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE,
    }]);
    vi.mocked(listFlashcards).mockRejectedValueOnce(new Error("Cards unavailable"));

    renderWithQueryClient();

    const deckSelect = screen.getByTestId("generate-deck-select");
    fireEvent.mouseDown(within(deckSelect).getByRole("combobox"));
    fireEvent.click(await screen.findByText("Deck One"));

    const alert = await expectInsideDesignSystemAlertAsync(
      "Failed to load flashcards for selected decks",
    );
    expect(alert).toHaveAttribute("role", "alert");
    fireEvent.click(within(alert).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(alert).not.toBeInTheDocument());
    expect(listFlashcards).toHaveBeenCalledTimes(2);
    expect(listFlashcards).toHaveBeenLastCalledWith(
      expect.objectContaining({ deck_id: 20 }),
    );
  });

  it("uses the server generation profile catalog when available", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [],
      pagination: { total_items: 0 },
    } as any);
    vi.mocked(listQuizGenerationProfiles).mockResolvedValue([
      {
        ...QUIZ_GENERATION_PROFILES[0],
        label: "Server Standard Recall",
      },
      {
        ...QUIZ_GENERATION_PROFILES[2],
        label: "Server Best of Five",
      },
    ]);

    renderWithQueryClient();

    const profileSelect = await screen.findByTestId("generate-profile-select");
    fireEvent.mouseDown(
      profileSelect.querySelector(".ant-select-selector") ?? profileSelect,
    );

    expect(await screen.findByText("Server Best of Five")).toBeInTheDocument();
  });

  it("falls back to bundled generation profiles when the catalog request fails", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [],
      pagination: { total_items: 0 },
    } as any);
    vi.mocked(listQuizGenerationProfiles).mockRejectedValue(
      new Error("catalog unavailable"),
    );

    renderWithQueryClient();

    const profileSelect = await screen.findByTestId("generate-profile-select");
    fireEvent.mouseDown(
      profileSelect.querySelector(".ant-select-selector") ?? profileSelect,
    );

    expect(await screen.findByText("Best of Five")).toBeInTheDocument();
  });

  it("uses server-side media search when search term is entered", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 1, title: "Doc 1", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);

    vi.mocked(tldwClient.searchMedia).mockResolvedValue({
      items: [{ id: 9, title: "Cell Notes", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(tldwClient.listMedia).toHaveBeenCalledWith({
        page: 1,
        results_per_page: 50,
      });
    });

    const combobox = screen.getAllByRole("combobox")[0];
    fireEvent.mouseDown(combobox);
    fireEvent.change(combobox, { target: { value: "cell" } });

    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 400));
    });

    await waitFor(() => {
      expect(tldwClient.searchMedia).toHaveBeenCalledWith(
        { query: "cell" },
        { page: 1, results_per_page: 50 },
      );
    });
  }, 20000);

  it("submits mixed sources in generation payload", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Biology Notes", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);
    vi.mocked(tldwClient.listNotes).mockResolvedValue({
      items: [{ id: "note-1", title: "Lecture Notes" }],
    } as any);
    vi.mocked(listDecks).mockResolvedValue([
      { id: 20, name: "Deck One" },
    ] as any);
    vi.mocked(listFlashcards).mockResolvedValue({
      items: [
        { uuid: "card-1", deck_id: 20, front: "ATP", back: "Energy currency" },
      ],
      count: 1,
    } as any);

    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 42, name: "Cell Biology Checkpoint" },
      questions: [{ id: 1 }, { id: 2 }, { id: 3 }],
    }));
    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false,
    } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Biology Notes (pdf)"));

    const noteCombobox = screen.getAllByRole("combobox")[1];
    fireEvent.mouseDown(noteCombobox);
    fireEvent.click(await screen.findByText("Lecture Notes"));

    const deckCombobox = screen.getAllByRole("combobox")[2];
    fireEvent.mouseDown(deckCombobox);
    fireEvent.click(await screen.findByText("Deck One"));

    await waitFor(() => {
      expect(listFlashcards).toHaveBeenCalledWith(
        expect.objectContaining({ deck_id: 20, due_status: "all" }),
      );
    });

    const cardCombobox = screen.getAllByRole("combobox")[3];
    fireEvent.mouseDown(cardCombobox);
    fireEvent.click(await screen.findByText("Deck One: ATP - Energy currency"));

    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    expect(mutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        request: expect.objectContaining({
          sources: expect.arrayContaining([
            { source_type: "media", source_id: "10" },
            { source_type: "note", source_id: "note-1" },
            { source_type: "flashcard_deck", source_id: "20" },
            { source_type: "flashcard_card", source_id: "card-1" },
          ]),
        }),
      }),
    );
  }, 20000);

  it("keeps generate button disabled when no sources are selected", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Biology Notes", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);

    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 42, name: "Cell Biology Checkpoint" },
      questions: [{ id: 1 }],
    }));
    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false,
    } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    const generateButton = screen.getByRole("button", {
      name: /Generate Quiz/i,
    });
    expect(generateButton).toBeDisabled();
    const warning = expectInsideDesignSystemAlert(
      "Select at least one source to generate a quiz.",
    );
    expect(warning).toHaveAttribute("role", "alert");
    fireEvent.click(generateButton);
    expect(mutateAsync).not.toHaveBeenCalled();
  }, 20000);

  it("summarizes selected sources and lets users remove them before generation", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Biology Notes", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);
    vi.mocked(tldwClient.listNotes).mockResolvedValue({
      items: [{ id: "note-1", title: "Lecture Notes" }],
    } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Biology Notes (pdf)"));

    const noteCombobox = screen.getAllByRole("combobox")[1];
    fireEvent.mouseDown(noteCombobox);
    fireEvent.click(await screen.findByText("Lecture Notes"));

    expect(screen.getByTestId("generate-selected-sources")).toHaveTextContent(
      "Media",
    );
    expect(screen.getByTestId("generate-selected-sources")).toHaveTextContent(
      "Biology Notes",
    );
    expect(screen.getByTestId("generate-selected-sources")).toHaveTextContent(
      "Notes",
    );
    expect(screen.getByTestId("generate-selected-sources")).toHaveTextContent(
      "Lecture Notes",
    );
    expect(screen.getByTestId("generate-generation-brief")).toHaveTextContent(
      "2 sources selected",
    );

    fireEvent.click(
      screen.getByRole("button", { name: /Remove Biology Notes/i }),
    );

    expect(
      screen.getByTestId("generate-selected-sources"),
    ).not.toHaveTextContent("Biology Notes");
    expect(screen.getByTestId("generate-generation-brief")).toHaveTextContent(
      "1 source selected",
    );
  }, 20000);

  it("clears the study materials toggle when the selected media is removed", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Biology Notes", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);

    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 42, name: "Cell Biology Checkpoint" },
      questions: [{ id: 1 }],
    }));
    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false,
    } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Biology Notes (pdf)"));

    const studyMaterialsToggle = screen.getByRole("checkbox", {
      name: /Also generate a flashcard deck/i,
    });
    fireEvent.click(studyMaterialsToggle);
    expect(studyMaterialsToggle).toBeChecked();

    fireEvent.click(
      screen.getByRole("button", { name: /Remove Biology Notes/i }),
    );

    expect(
      screen.getByRole("checkbox", {
        name: /Also generate a flashcard deck/i,
      }),
    ).not.toBeChecked();

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Biology Notes (pdf)"));
    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    expect(generateFlashcards).not.toHaveBeenCalled();
  }, 20000);

  it("shows preview-first flow and passes focus topics in generation payload", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Biology Notes", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);

    const onNavigateToTake = vi.fn();
    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 42, name: "Cell Biology Checkpoint" },
      questions: [{ id: 1 }, { id: 2 }, { id: 3 }],
    }));

    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false,
    } as any);

    renderWithQueryClient({ onNavigateToTake });

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Biology Notes (pdf)"));

    const allComboboxes = screen.getAllByRole("combobox");
    const focusInput = allComboboxes[allComboboxes.length - 1];
    fireEvent.mouseDown(focusInput);
    fireEvent.change(focusInput, { target: { value: "cell membrane" } });
    fireEvent.keyDown(focusInput, { key: "Enter", code: "Enter" });
    fireEvent.change(focusInput, { target: { value: "mitosis" } });
    fireEvent.keyDown(focusInput, { key: "Enter", code: "Enter" });

    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(screen.getByTestId("generate-preview-card")).toBeInTheDocument();
    });

    expect(onNavigateToTake).not.toHaveBeenCalled();
    expect(mutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        request: expect.objectContaining({
          sources: [{ source_type: "media", source_id: "10" }],
          focus_topics: ["cell membrane", "mitosis"],
        }),
        signal: expect.any(AbortSignal),
      }),
    );

    fireEvent.click(screen.getByRole("button", { name: /Take Quiz/i }));
    expect(onNavigateToTake).toHaveBeenCalledWith({
      startQuizId: 42,
      highlightQuizId: 42,
      sourceTab: "generate",
    });
  }, 20000);

  it("applies Best of Five profile defaults in generation payload", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Clinical Notes", type: "pdf" }],
      pagination: { total_items: 1 }
    } as any)

    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 42, name: "Clinical BOF" },
      questions: [{ id: 1 }, { id: 2 }, { id: 3 }, { id: 4 }, { id: 5 }]
    }))

    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    renderWithQueryClient()

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument()
    })

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0])
    fireEvent.click(await screen.findByText("Clinical Notes (pdf)"))

    const profileSelect = screen.getByTestId("generate-profile-select")
    fireEvent.mouseDown(profileSelect.querySelector(".ant-select-selector") ?? profileSelect)
    fireEvent.click(await screen.findByText("Best of Five"))

    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }))

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(mutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        request: expect.objectContaining({
          sources: [{ source_type: "media", source_id: "10" }],
          generation_profile: "best_of_five",
          num_questions: 5,
          question_types: ["multiple_choice"]
        }),
        signal: expect.any(AbortSignal)
      })
    )
  }, 20000)

  it("exposes the available Assertion / Reasoning fallback profile", () => {
    expect(QUIZ_GENERATION_PROFILES.find((profile) => profile.id === "assertion_reasoning")).toMatchObject({
      label: "Assertion / Reasoning",
      status: "available",
      default_num_questions: 5,
      default_difficulty: "mixed",
      default_question_types: ["multiple_choice"]
    })
  })

  it("applies Assertion / Reasoning profile defaults in generation payload", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Clinical Notes", type: "pdf" }],
      pagination: { total_items: 1 }
    } as any)

    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 42, name: "Clinical Assertion / Reasoning" },
      questions: [{ id: 1 }, { id: 2 }, { id: 3 }, { id: 4 }, { id: 5 }]
    }))

    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    renderWithQueryClient()

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument()
    })

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0])
    fireEvent.click(await screen.findByText("Clinical Notes (pdf)"))

    const profileSelect = screen.getByTestId("generate-profile-select")
    fireEvent.mouseDown(profileSelect.querySelector(".ant-select-selector") ?? profileSelect)
    fireEvent.click(await screen.findByText("Assertion / Reasoning"))

    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }))

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(mutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        request: expect.objectContaining({
          sources: [{ source_type: "media", source_id: "10" }],
          generation_profile: "assertion_reasoning",
          num_questions: 5,
          difficulty: "mixed",
          question_types: ["multiple_choice"]
        }),
        signal: expect.any(AbortSignal)
      })
    )
  }, 20000)

  it("exposes the available EMQ profile and grouped question contract", () => {
    const questionBase: QuestionBase = {
      id: 1,
      quiz_id: 7,
      question_type: "multiple_choice",
      question_text: "Choose the most likely diagnosis.",
      options: ["Diagnosis A", "Diagnosis B"],
      group_id: null,
      group_prompt: null,
      points: 1,
      order_index: 0,
      deleted: false,
      client_id: "test",
      version: 1
    }
    const questionCreate: QuestionCreate = {
      question_type: "multiple_choice",
      question_text: "Choose the most likely diagnosis.",
      options: ["Diagnosis A", "Diagnosis B"],
      correct_answer: 0,
      group_id: "clinical-emq",
      group_prompt: "For each patient, choose one diagnosis from the shared bank."
    }
    const questionUpdate: QuestionUpdate = {
      group_id: null,
      group_prompt: null
    }
    const importQuestion: QuizImportQuestion = {
      question_type: "multiple_choice",
      question_text: "Choose the most likely diagnosis.",
      options: ["Diagnosis A", "Diagnosis B"],
      correct_answer: 0,
      group_id: "clinical-emq",
      group_prompt: "For each patient, choose one diagnosis from the shared bank."
    }

    expect(questionBase.group_id).toBeNull()
    expect(questionCreate.group_id).toBe("clinical-emq")
    expect(questionUpdate.group_prompt).toBeNull()
    expect(importQuestion.group_prompt).toContain("shared bank")
    expect(QUIZ_GENERATION_PROFILES.find((profile) => profile.id === "emq")).toMatchObject({
      label: "EMQ",
      status: "available",
      default_num_questions: 5,
      default_question_types: ["multiple_choice"]
    })
  })

  it("applies EMQ profile defaults in generation payload", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 10, title: "Clinical Notes", type: "pdf" }],
      pagination: { total_items: 1 }
    } as any)

    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 42, name: "Clinical EMQ" },
      questions: [{ id: 1 }, { id: 2 }, { id: 3 }, { id: 4 }, { id: 5 }]
    }))

    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    renderWithQueryClient()

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument()
    })

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0])
    fireEvent.click(await screen.findByText("Clinical Notes (pdf)"))

    const profileSelect = screen.getByTestId("generate-profile-select")
    fireEvent.mouseDown(profileSelect.querySelector(".ant-select-selector") ?? profileSelect)
    fireEvent.click(await screen.findByText("EMQ"))

    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }))

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(mutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        request: expect.objectContaining({
          sources: [{ source_type: "media", source_id: "10" }],
          generation_profile: "emq",
          num_questions: 5,
          question_types: ["multiple_choice"]
        }),
        signal: expect.any(AbortSignal)
      })
    )
  }, 20000)

  it("supports canceling in-flight generation and does not navigate", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 5, title: "Long Transcript", type: "audio" }],
      pagination: { total_items: 1 },
    } as any);

    const onNavigateToTake = vi.fn();
    const mutateAsync = vi.fn(
      ({ signal }: { signal?: AbortSignal }) =>
        new Promise((resolve, reject) => {
          signal?.addEventListener(
            "abort",
            () => {
              const abortError = new Error("aborted");
              abortError.name = "AbortError";
              reject(abortError);
            },
            { once: true },
          );
        }),
    );

    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false,
    } as any);

    renderWithQueryClient({ onNavigateToTake });

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Long Transcript (audio)"));

    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    const cancelButton = await screen.findByTestId("generate-cancel-button");
    fireEvent.click(cancelButton);

    await waitFor(() => {
      expect(
        screen.queryByTestId("generate-cancel-button"),
      ).not.toBeInTheDocument();
    });

    expect(onNavigateToTake).not.toHaveBeenCalled();
    expect(mutateAsync).toHaveBeenCalledTimes(1);
    const mutationCall = mutateAsync.mock.calls[0]?.[0];
    expect(mutationCall?.signal).toBeInstanceOf(AbortSignal);
    expect(mutationCall?.signal?.aborted).toBe(true);
  }, 20000);

  it("supports canceling while combined flashcard generation is in flight", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 77, title: "Biology Source", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);
    vi.mocked(tldwClient.getMediaDetails).mockImplementation(
      async (_mediaId, options) => {
        if (options?.include_content) {
          return {
            content: {
              text: "Mitosis and meiosis are core processes in cell division.",
            },
          } as any;
        }
        return { content: { word_count: 1200 } } as any;
      },
    );

    let flashcardsSignal: AbortSignal | undefined;
    vi.mocked(generateFlashcards).mockImplementation(
      (_input: any, options?: { signal?: AbortSignal }) => {
        flashcardsSignal = options?.signal;
        return new Promise((_, reject) => {
          options?.signal?.addEventListener(
            "abort",
            () => {
              const abortError = new Error("aborted");
              abortError.name = "AbortError";
              reject(abortError);
            },
            { once: true },
          );
        }) as any;
      },
    );

    const onNavigateToTake = vi.fn();
    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync: vi.fn(async () => ({
        quiz: { id: 99, name: "Biology Mastery" },
        questions: [{ id: 1 }, { id: 2 }],
      })),
      isPending: false,
    } as any);

    renderWithQueryClient({ onNavigateToTake });

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Biology Source (pdf)"));
    fireEvent.click(screen.getByTestId("generate-study-materials-toggle"));
    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(generateFlashcards).toHaveBeenCalledTimes(1);
    });
    expect(flashcardsSignal).toBeInstanceOf(AbortSignal);

    fireEvent.click(await screen.findByTestId("generate-cancel-button"));

    await waitFor(() => {
      expect(
        screen.queryByTestId("generate-cancel-button"),
      ).not.toBeInTheDocument();
    });

    expect(flashcardsSignal?.aborted).toBe(true);
    expect(createDeck).not.toHaveBeenCalled();
    expect(createFlashcard).not.toHaveBeenCalled();
    expect(
      screen.queryByTestId("generate-preview-card"),
    ).not.toBeInTheDocument();
    expect(onNavigateToTake).not.toHaveBeenCalled();
  }, 20000);

  it("shows question-count recommendation guidance tied to selected media length", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 21, title: "Lengthy Source", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);
    vi.mocked(tldwClient.getMediaDetails).mockResolvedValue({
      content: { word_count: 2400 },
    } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Lengthy Source (pdf)"));

    await waitFor(() => {
      expect(
        screen.getByTestId("generate-question-count-guidance"),
      ).toHaveTextContent(
        "Estimated source length: ~2,400 words. Recommended: 10-20 questions.",
      );
    });

    expect(
      screen.getByTestId("generate-difficulty-guidance"),
    ).toHaveTextContent("Easy: Basic recall and straightforward definitions.");
  }, 20000);

  it("can generate quiz and flashcards together and expose both destination links", async () => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 77, title: "Biology Source", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);
    vi.mocked(tldwClient.getMediaDetails).mockImplementation(
      async (_mediaId, options) => {
        if (options?.include_content) {
          return {
            content: {
              text: "Mitosis and meiosis are core processes in cell division.",
            },
          } as any;
        }
        return { content: { word_count: 1200 } } as any;
      },
    );
    vi.mocked(generateFlashcards).mockResolvedValue({
      flashcards: [
        { front: "Mitosis", back: "Cell division for growth and repair" },
        { front: "Meiosis", back: "Cell division creating gametes" },
      ],
      count: 2,
    } as any);
    vi.mocked(createDeck).mockResolvedValue({
      id: 55,
      name: "Biology Source - Flashcards",
    } as any);
    vi.mocked(createFlashcard).mockResolvedValue({
      uuid: "card-1",
    } as any);

    const mutateAsync = vi.fn(async () => ({
      quiz: { id: 99, name: "Biology Mastery" },
      questions: [{ id: 1 }, { id: 2 }],
    }));
    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync,
      isPending: false,
    } as any);

    renderWithQueryClient();

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Biology Source (pdf)"));
    fireEvent.click(screen.getByTestId("generate-study-materials-toggle"));
    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(screen.getByTestId("generate-preview-card")).toBeInTheDocument();
      expect(
        screen.getByTestId("generate-study-materials-summary"),
      ).toBeInTheDocument();
    });
    expect(expectInsideDesignSystemAlert(/Flashcards ready: 2 cards saved/)).toHaveAttribute(
      "role",
      "alert",
    );

    expect(generateFlashcards).toHaveBeenCalledWith(
      expect.objectContaining({
        num_cards: 10,
        difficulty: "mixed",
      }),
      { signal: expect.any(AbortSignal), requestScope: expect.objectContaining({ userId: 1, config: expect.objectContaining({ serverUrl: "https://quiz.test" }) }) },
    );
    expect(createDeck).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "Biology Mastery - Flashcards",
      }),
      { signal: expect.any(AbortSignal), requestScope: expect.objectContaining({ userId: 1, config: expect.objectContaining({ serverUrl: "https://quiz.test" }) }) },
    );
    expect(createFlashcard).toHaveBeenCalledTimes(2);

    fireEvent.click(screen.getByTestId("generate-open-flashcards-button"));
    expect(navigationMocks.navigate).toHaveBeenCalledWith(
      expect.stringContaining(
        "/flashcards?tab=review&study_source=quiz&quiz_id=99&deck_id=55",
      ),
    );
  }, 20000);

  it.each([
    { hasSource: false, outcome: "continue" },
    { hasSource: true, outcome: "continue" },
    { hasSource: true, outcome: "abandon" },
    { hasSource: true, outcome: "failed-navigation" },
    { hasSource: true, outcome: "authority-change" },
  ])("surfaces a private fallback only when source exists ($hasSource, $outcome)", async ({ hasSource, outcome }) => {
    vi.mocked(tldwClient.listMedia).mockResolvedValue({
      items: [{ id: 88, title: "Sparse Source", type: "pdf" }],
      pagination: { total_items: 1 },
    } as any);
    vi.mocked(tldwClient.getMediaDetails).mockImplementation(
      async (_mediaId, options) => {
        if (options?.include_content) {
          return hasSource ? { content: { text: "Exact private source" } } : {};
        }
        return { content: { word_count: 400 } } as any;
      },
    );
    vi.mocked(useGenerateQuizMutation).mockReturnValue({
      mutateAsync: vi.fn(async () => ({
        quiz: { id: 33, name: "Sparse Quiz" },
        questions: [{ id: 1 }],
      })),
      isPending: false,
    } as any);

    const mountedSource = renderWithQueryClient();
    // A successful router transition removes the actual source component.
    navigationMocks.navigate.mockImplementation(() => mountedSource.unmount());

    await waitFor(() => {
      expect(screen.getByText("1 media items available")).toBeInTheDocument();
    });

    fireEvent.mouseDown(screen.getAllByRole("combobox")[0]);
    fireEvent.click(await screen.findByText("Sparse Source (pdf)"));
    fireEvent.click(screen.getByTestId("generate-study-materials-toggle"));
    fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));

    await waitFor(() => {
      expect(screen.getByTestId("generate-preview-card")).toBeInTheDocument();
      expect(
        screen.getByTestId("generate-study-materials-summary"),
      ).toBeInTheDocument();
    });
    expect(expectInsideDesignSystemAlert("Flashcard generation needs attention.")).toHaveAttribute(
      "role",
      "alert",
    );

    const { FLASHCARDS_GENERATE_HANDOFF_PREFIX } = await import("@/services/tldw/flashcards-generate-handoff");
    const transferKeys = () => Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)).filter(key => key?.startsWith(FLASHCARDS_GENERATE_HANDOFF_PREFIX));
    if (outcome === "abandon" || outcome === "authority-change") {
      expect(transferKeys()).toHaveLength(1);
      if (outcome === "abandon") mountedSource.unmount();
      else act(() => window.dispatchEvent(new Event("tldw:auth-principal-changed")));
      await waitFor(() => expect(transferKeys()).toHaveLength(0));
      expect(navigationMocks.navigate).not.toHaveBeenCalled();
      return;
    }
    if (outcome === "failed-navigation") {
      navigationMocks.navigate.mockImplementationOnce(() => { throw new Error("Navigation failed"); });
      fireEvent.click(screen.getByTestId("generate-continue-flashcards-button"));
      expect(await screen.findByText(/Flashcards could not be opened/)).toBeInTheDocument();
      expect(transferKeys()).toHaveLength(1);
      expect(screen.getByTestId("generate-preview-card")).toBeInTheDocument();
      navigationMocks.navigate.mockClear();
    }
    fireEvent.click(screen.getByTestId("generate-continue-flashcards-button"));
    const route = navigationMocks.navigate.mock.calls[0][0];
    expect(route).not.toContain("Exact private source");
    expect(route).not.toContain("Sparse Source");
    if (hasSource) {
      expect(generateFlashcards).toHaveBeenCalled();
      expect(route).toContain("generate_handoff=");
      const { loadServicePromptSnapshot } = await import("@/services/service-prompts");
      const { flashcardsHandoffAuthority } = await import("@/services/tldw/flashcards-generate-transfer");
      const { consumeFlashcardsGenerateHandoff } = await import("@/services/tldw/flashcards-generate-handoff");
      const snapshot = await loadServicePromptSnapshot([]);
      try { expect(await consumeFlashcardsGenerateHandoff(new URL(route, "https://app.test").searchParams.get("generate_handoff")!, flashcardsHandoffAuthority(snapshot))).toMatchObject({ text: "Exact private source", sourceId: "88", sourceTitle: "Sparse Source" }); }
      finally { snapshot.release(); }
    } else {
      expect(generateFlashcards).not.toHaveBeenCalled();
      expect(route).toBe("/flashcards?tab=importExport");
    }
  }, 20000);
});

vi.mock("@/services/tldw-server", () => ({ getWebSearchPrompt: vi.fn(), promptForRag: vi.fn(), LEGACY_SERVICE_PROMPT_DEFAULTS: {} }));

vi.mock("@plasmohq/storage", async () => import("../../../../../../../tldw-frontend/extension/shims/plasmo-storage"));
vi.mock("@/services/tldw/deployment-mode", () => ({ isHostedTldwDeployment: () => false }));
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { initialize: async () => {}, ensureConfigForRequest: async () => JSON.parse(window.localStorage.getItem("tldwConfig") || "null") } }));
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: { getCurrentUser: async () => ({ id: 1, is_active: true }) } }));

afterEach(() => vi.unstubAllGlobals());
