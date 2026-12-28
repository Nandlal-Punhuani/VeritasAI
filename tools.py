from urllib.parse import urlparse
import ipaddress
import socket

from ddgs import DDGS
from playwright.sync_api import sync_playwright


def search_web(query: str) -> str:
    """Search the web and return result titles, URLs, and snippets."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))

        if not results:
            return "No search results were returned."

        formatted = []
        for item in results:
            formatted.append(
                "Title: " + str(item.get("title", "Unknown")) +
                "\nURL: " + str(item.get("href", "")) +
                "\nSnippet: " + str(item.get("body", ""))
            )

        return "\n\n".join(formatted)

    except Exception as exc:
        return "Search error: " + str(exc)


def _is_public_host(hostname: str) -> bool:
    """Basic check that a hostname resolves only to public IP addresses."""
    try:
        addresses = socket.getaddrinfo(
            hostname, None, type=socket.SOCK_STREAM
        )
        if not addresses:
            return False

        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                return False

        return True
    except Exception:
        return False


def browse_page(url: str) -> str:
    """Read visible text from a public HTTPS webpage."""
    try:
        parsed = urlparse(url)

        if parsed.scheme != "https" or not parsed.hostname:
            return "Only public HTTPS URLs are allowed."

        if not _is_public_host(parsed.hostname):
            return "The website address is not allowed."

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()

            # Apply the host check to page requests, including redirects/resources.
            def check_request(route):
                request_url = urlparse(route.request.url)
                if (
                    request_url.scheme != "https"
                    or not request_url.hostname
                    or not _is_public_host(request_url.hostname)
                ):
                    route.abort()
                else:
                    route.continue_()

            page.route("**/*", check_request)
            page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=20000,
            )

            final_url = urlparse(page.url)
            if (
                final_url.scheme != "https"
                or not final_url.hostname
                or not _is_public_host(final_url.hostname)
            ):
                browser.close()
                return "The page redirected to an address that is not allowed."

            text = page.locator("body").inner_text(timeout=10000)
            browser.close()

        if not text.strip():
            return "No readable page text was found."

        return "Page URL: " + url + "\n\n" + text[:7000]

    except Exception as exc:
        return "Page reading error: " + str(exc)
