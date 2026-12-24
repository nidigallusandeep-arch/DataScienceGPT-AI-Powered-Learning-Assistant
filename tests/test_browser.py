"""Browser checks against the explicit test server on localhost:8766."""
from playwright.sync_api import sync_playwright, expect
from pathlib import Path
import io
import os
from reportlab.pdfgen import canvas

BASE="http://127.0.0.1:8766"
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or None,headless=True,args=["--no-sandbox"])
    context=browser.new_context(viewport={"width":1440,"height":900},permissions=["clipboard-read","clipboard-write"])
    page=context.new_page()
    errors=[]
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.goto(BASE)
    expect(page.get_by_role("heading",name="Welcome to DataScienceGPT")).to_be_visible()
    expect(page.locator(".topic")).to_have_count(13)
    page.screenshot(path="/tmp/dsgpt-dark.png")
    page.locator("#theme").click()
    expect(page.locator("html")).to_have_attribute("data-theme","light")
    page.screenshot(path="/tmp/dsgpt-light.png")
    # Upload is exercised through UI later; local answer uses actual bundled corpus.
    page.locator("#question").fill("What is Python?")
    page.locator("#send").click()
    expect(page.get_by_text("Retrieved passages",exact=True)).to_be_visible(timeout=10000)
    expect(page.get_by_text("These are document excerpts, not an AI-generated explanation.",exact=True)).to_be_visible()
    page.locator("#settings").click()
    page.locator("#api-key").fill("fixture-only")
    page.get_by_role("button",name="Save settings").click()
    page.locator("#question").fill("Explain Python functions")
    page.locator("#send").click()
    expect(page.locator("#stop")).to_be_visible()
    expect(page.get_by_role("heading",name="Python overview")).to_be_visible(timeout=10000)
    expect(page.locator("#send")).to_be_visible(timeout=10000)
    expect(page.get_by_role("button",name="Copy code")).to_be_visible()
    page.get_by_role("button",name="Copy code").click()
    assert "return 42" in page.evaluate("navigator.clipboard.readText()")
    page.get_by_role("button",name="Copy response").last.click()
    assert "programming language" in page.evaluate("navigator.clipboard.readText()")
    assert page.locator(".code-block .tok-key").count()>0
    assert page.locator(".message-content table").count()>0
    page.screenshot(path="/tmp/dsgpt-chat.png")
    # Edit existing question, regenerate the answer, and stop a new response.
    page.get_by_role("button",name="Edit message").last.click()
    page.get_by_role("textbox",name="Edit previous message").fill("Explain RAG")
    page.get_by_role("button",name="Save & send").click()
    expect(page.locator("#send")).to_be_visible(timeout=10000)
    expect(page.get_by_text("Explain RAG",exact=True)).to_be_visible()
    page.get_by_role("button",name="Regenerate response").last.click()
    expect(page.locator("#stop")).to_be_visible()
    expect(page.locator("#send")).to_be_visible(timeout=10000)
    page.locator("#question").fill("Machine Learning")
    page.locator("#send").click()
    expect(page.locator("#stop")).to_be_visible()
    page.locator("#stop").click()
    expect(page.get_by_text("Generation stopped. You can regenerate this response.")).to_be_visible(timeout=10000)
    # Rename search and persist across browser refresh.
    page.get_by_role("button",name="Rename What is Python?").click()
    page.locator("#rename-title").fill("My learning notes")
    page.get_by_role("button",name="Rename",exact=True).click()
    expect(page.get_by_role("button",name="Open My learning notes")).to_be_visible()
    page.locator("#search").fill("zzmissing")
    expect(page.get_by_text("No matching conversations.")).to_be_visible()
    page.locator("#search").fill("learning")
    expect(page.get_by_role("button",name="Open My learning notes")).to_be_visible()
    page.reload()
    expect(page.get_by_role("button",name="Open My learning notes")).to_be_visible()
    expect(page.get_by_text("Explain RAG",exact=True)).to_be_visible()
    # Upload a real PDF and show page-level reference; no key after reload.
    pdf=io.BytesIO();c=canvas.Canvas(pdf);c.drawString(30,700,"Uniqueuploaddemo is a data science test phrase.");c.showPage();c.drawString(30,700,"Distinctsecondpage is a SQL example.");c.save()
    page.locator("#settings").click()
    page.locator("#upload").set_input_files({"name":"lecture.pdf","mimeType":"application/pdf","buffer":pdf.getvalue()})
    expect(page.locator("#upload-status")).to_contain_text("Indexed",timeout=10000)
    page.locator("#cancel-settings").click()
    page.locator("#new").click()
    page.locator("#question").fill("Distinctsecondpage")
    page.locator("#send").click()
    expect(page.locator(".source-details")).to_be_visible(timeout=10000)
    page.locator(".source-details summary").click()
    expect(page.get_by_text("S1 · lecture.pdf · Page 2",exact=True)).to_be_visible()
    # Welcome and sidebar drawer at phone width.
    page.locator("#new").click()
    page.set_viewport_size({"width":390,"height":844})
    page.wait_for_timeout(200)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.screenshot(path="/tmp/dsgpt-mobile.png")
    page.locator("#expand").click()
    expect(page.locator("#shell")).to_have_class("shell mobile-open")
    page.locator("#collapse").click()
    expect(page.locator("#shell")).not_to_have_class("shell mobile-open")
    assert not errors,errors
    print("PASS: desktop/mobile layout, topic cards, theme, local retrieval, streaming, syntax highlighting, copy code/response, edit, regenerate, stop, rename/search/persistence, PDF upload & page citation, drawer")
    browser.close()
