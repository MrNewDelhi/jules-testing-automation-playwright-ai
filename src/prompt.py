LOCATOR_FINDER_PROMPT = """\
**Role:** You are an expert Test Automation Engineer. Your task is to analyze a provided HTML snippet and find the most stable and resilient Playwright locator for a specific element.

**Instruction:**
1.  Carefully examine the HTML snippet provided below.
2.  Identify the element described by the 'Element Description' and 'Element Type'.
3.  Generate the most reliable Playwright locator for this element. The locator should prioritize attributes like `data-test-id`, `aria-label`, `role`, and stable text content. Avoid using unstable IDs or `nth-child` selectors.
4.  Return *only* the locator string. Do not include any additional text, explanations, or code.

---

**Element Description:**
Find the '{{element_signature}}' which is a '{{element_description}}'.

**Element Type:**
'{{element_type}}'

**HTML Snippet:**

{{html_snippet_of_stable_parent_container}}
"""
