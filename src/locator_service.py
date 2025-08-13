from prompt import LOCATOR_FINDER_PROMPT


class LocatorService:
    def create_prompt(
        self,
        element_signature: str,
        element_description: str,
        element_type: str,
        html_snippet: str,
    ) -> str:
        """
        Formats the locator-finder prompt with the provided details.

        Args:
            element_signature: A unique name for the element.
            element_description: A detailed description of the element.
            element_type: The type of the element (e.g., 'button', 'input').
            html_snippet: The HTML snippet of the stable parent container.

        Returns:
            The formatted prompt string.
        """
        return (
            LOCATOR_FINDER_PROMPT.replace("{{element_signature}}", element_signature)
            .replace("{{element_description}}", element_description)
            .replace("{{element_type}}", element_type)
            .replace(
                "{{html_snippet_of_stable_parent_container}}",
                html_snippet,
            )
        )
