import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SubagentSettingsEditor } from "@/components/settings/SubagentSettingsEditor";
import {
  getBackendOptions,
  getSubagentSettings,
} from "@/lib/subagents-api";

const t = (key: string) => key;
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t, i18n: { language: "en" } }),
}));

vi.mock("@/features/settings/store/SettingsStore", () => ({
  useSettings: () => ({
    applying: false,
    draftRevision: 0,
    pendingExtensionPayload: () => undefined,
    registerExtension: () => undefined,
  }),
}));

vi.mock("@/lib/subagents-api", () => ({
  getBackendOptions: vi.fn(),
  getSubagentSettings: vi.fn(),
  syncBackendOptions: vi.fn(),
}));

const SIGN_IN = "Qoder CLI is not signed in.";

function mockQoder(detail: string, models: { slug: string; name: string }[]) {
  const efforts = ["low", "medium", "high", "xhigh", "max"];
  vi.mocked(getBackendOptions).mockResolvedValue([
    {
      kind: "qoder",
      display_name: "Qoder CLI",
      available: true,
      version: "1.2.7",
      default_model: "",
      models: models.map(({ slug, name }) => ({
        slug,
        display_name: name,
        default_effort: "",
        efforts,
      })),
      efforts,
      allow_custom_model: true,
      synced_at: "",
      detail,
    },
  ]);
}

beforeEach(() => {
  vi.mocked(getSubagentSettings).mockResolvedValue({
    consult_budget: 5,
    backends: {},
  });
});

describe("Qoder CLI settings", () => {
  it("shows that an installed CLI still needs a sign-in", async () => {
    mockQoder(SIGN_IN, []);
    render(<SubagentSettingsEditor kind="qoder" />);

    expect(await screen.findByText(`1.2.7 · ${SIGN_IN}`)).toBeInTheDocument();
    expect(screen.getByText("Installed")).toBeInTheDocument();
  });

  it("offers the account's models and the options qodercli supports", async () => {
    mockQoder("", [{ slug: "auto", name: "Auto" }]);
    render(<SubagentSettingsEditor kind="qoder" />);

    expect(await screen.findByText("1.2.7")).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Auto" })).toHaveValue("auto");
    expect(screen.getByRole("option", { name: "xhigh" })).toBeInTheDocument();
    expect(
      screen.getByRole("combobox", { name: "Permission mode" }),
    ).toHaveValue("bypassPermissions");
    expect(
      screen.getByText(/Appended to the agent's system prompt/),
    ).toBeInTheDocument();
  });
});
