import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Home from "@/app/page";
import homeExample from "@/lib/home-example.json";

describe("the home page's example ranking", () => {
  it("shows each generated row in order, and which options need a prescription", () => {
    render(<Home />);

    expect(screen.getByText(homeExample.person)).toBeInTheDocument();
    const rows = homeExample.rows.map((row) => screen.getByText(row.name).closest("li")!);
    expect(Array.from(rows[0].parentElement!.children)).toEqual(rows);
    homeExample.rows.forEach((row, index) => {
      const item = within(rows[index]);
      expect(item.getByText(`+${row.days.toFixed(1)}`)).toBeInTheDocument();
      const chance =
        row.p_benefit === null ? "Not estimated" : `${Math.round(row.p_benefit * 100)}%`;
      expect(item.getByText(chance)).toBeInTheDocument();
      expect(item.getByText(`$${Math.round(row.annual_cost)}`)).toBeInTheDocument();
      expect(item.queryAllByText(/clinician required/)).toHaveLength(
        row.category === "rx" ? 1 : 0
      );
    });
    expect(homeExample.rows.some((row) => row.category === "rx")).toBe(true);
  });
});
