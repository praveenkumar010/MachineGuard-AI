"""Exercise the deployed static site with Chromium, including mobile viewport."""
from pathlib import Path
from threading import Thread
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from functools import partial
from playwright.sync_api import sync_playwright
server=ThreadingHTTPServer(("127.0.0.1",0),partial(SimpleHTTPRequestHandler,directory=str(Path("site").resolve())))
Thread(target=server.serve_forever,daemon=True).start()
try:
    with sync_playwright() as p:
        browser=p.chromium.launch()
        for viewport in [{"width":390,"height":844},{"width":1280,"height":900}]:
            page=browser.new_page(viewport=viewport)
            errors=[];page.on("pageerror",lambda err:errors.append(str(err)))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.locator("#submit").wait_for()
            page.wait_for_function("!document.querySelector('#submit').disabled",timeout=60000)
            page.locator("#submit").click()
            page.locator("#output").get_by_text("Estimated remaining life").wait_for()
            assert not errors,errors
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"),"horizontal overflow"
            page.close()
        browser.close()
    print("Mobile and desktop Chromium smoke tests passed")
finally:
    server.shutdown()
