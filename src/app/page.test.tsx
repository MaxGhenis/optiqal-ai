import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Home from "@/app/page";
import homeExample from "@/lib/home-example.json";

describe("the home page's example ranking", () => {
  it("shows each generated row, and which options need a prescription", () => {
    render(<Home />);

    expect(screen.getByText(homeExample.person)).toBeInTheDocument();
    for (const row of homeExample.rows) {
      const item = within(screen.getByText(row.name).closest("li")!);
      expect(item.getByText(`+${row.days.toFixed(1)}`)).toBeInTheDocument();
      const chance =
        row.p_benefit === null ? "Not estimated" : `${Math.round(row.p_benefit * 100)}%`;
      expect(item.getByText(chance)).toBeInTheDocument();
      expect(item.queryAllByText(/clinician required/)).toHaveLength(
        row.category === "rx" ? 1 : 0
      );
    }
    expect(homeExample.rows.some((row) => row.category === "rx")).toBe(true);
  });
});
