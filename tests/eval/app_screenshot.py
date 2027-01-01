"""Ingest the evaluation corpus in the real app, ask one question, take a screenshot.

Needs Ollama running and the app at http://localhost:8501.
"""
import sys

from playwright.sync_api import sync_playwright

HOUR = 3_600_000


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 900})
        page.goto("http://localhost:8501")
        folder = page.get_by_label("…or a documents folder")
        folder.fill("tests/eval/corpus", timeout=120_000)
        folder.press("Enter")
        page.wait_for_timeout(2000)
        page.get_by_role("button", name="Ingest folder").click()
        page.get_by_text("Ingested 14 docs").wait_for(timeout=HOUR)
        question = page.get_by_placeholder("Ask about your documents")
        question.fill("Who designed the GDPR compliance framework that Acme adopted?")
        question.press("Enter")
        page.get_by_text("Sources:").wait_for(timeout=HOUR)
        page.wait_for_timeout(8000)  # let the graph settle
        page.screenshot(path=sys.argv[1])
        browser.close()


if __name__ == "__main__":
    main()
