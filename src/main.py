from locator_service import LocatorService


def main():
    """
    Example usage of the LocatorService to generate a prompt for the LLM.
    """
    # 1. Initialize the LocatorService
    locator_service = LocatorService()

    # 2. Define the element details
    element_signature = "login_submit_button"
    element_description = "button to submit the user's login credentials"
    element_type = "button"
    html_snippet = """\
<div id="login-form-container">
  <h2>Login to your account</h2>
  <div class="form-group">
    <label for="email">Email</label>
    <input type="email" id="email" aria-label="Email address" placeholder="Enter your email">
  </div>
  <div class="form-group">
    <label for="password">Password</label>
    <input type="password" id="password" aria-label="Password" placeholder="Enter your password">
  </div>
  <button type="submit" data-test-id="submit-login-btn">Submit</button>
  <p>Forgot your password? <a href="/forgot-password">Click here</a></p>
</div>"""

    # 3. Create the prompt
    prompt = locator_service.create_prompt(
        element_signature=element_signature,
        element_description=element_description,
        element_type=element_type,
        html_snippet=html_snippet,
    )

    # 4. Print the generated prompt
    print(prompt)


if __name__ == "__main__":
    main()
