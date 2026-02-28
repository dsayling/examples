/**
 * Example 4: Requirements & Spec → BDD Converter
 *
 * The problem: Teams write requirements in plain language (user stories, acceptance
 * criteria, spec docs) but need them in BDD format (Feature/Scenario/Given-When-Then)
 * for automated testing. Converting manually is slow and produces inconsistent scenarios
 * that duplicate existing step definitions or contradict the domain glossary.
 *
 * What this does:
 *   1. Loads a domain glossary into ruvector — terms like "User", "Checkout", "Order"
 *      with precise definitions, so the LLM uses language that matches your codebase
 *   2. Loads already-written BDD step definitions into ruvector — Given/When/Then
 *      steps your team has already implemented in test code
 *   3. For each incoming requirement/spec:
 *      a. Retrieves the most relevant glossary terms (so the LLM speaks your domain)
 *      b. Finds the most relevant existing steps (so generated scenarios reuse them)
 *      c. Uses LangChain + ChatOllama to generate complete Gherkin scenarios
 *
 * Why ruvector + LangChain together:
 *   - ruvector finds semantically similar steps and terms, not just keyword matches.
 *     "proceed to payment" matches "When I proceed to checkout" even without shared words.
 *   - LangChain structures the LLM interaction: typed prompt templates, chained output
 *     parsers, and a clean interface to swap models without rewriting glue code.
 *   - Ollama runs everything locally — your specs and step definitions never leave
 *     your machine.
 *   - ruvector's self-learning: mark which generated scenarios were accepted, and
 *     future searches surface better-matching steps for similar requirements.
 *
 * Prerequisites:
 *   - Ollama running locally: https://ollama.com
 *   - Pull the embedding model:  ollama pull nomic-embed-text
 *   - Pull the chat model:       ollama pull llama3.2
 *   - Install dependencies:      npm install
 */

import { VectorDB } from 'ruvector';
import { OllamaEmbeddings } from '@langchain/ollama';
import { ChatOllama } from '@langchain/ollama';
import { ChatPromptTemplate } from '@langchain/core/prompts';
import { StringOutputParser } from '@langchain/core/output_parsers';

const OLLAMA_BASE_URL = process.env.OLLAMA_BASE_URL || 'http://localhost:11434';
const EMBEDDING_MODEL = process.env.OLLAMA_EMBED_MODEL || 'nomic-embed-text';
const CHAT_MODEL = process.env.OLLAMA_CHAT_MODEL || 'llama3.2';

// --- LangChain clients ---
// OllamaEmbeddings wraps the Ollama /api/embeddings endpoint with a consistent
// interface. Swap to OpenAIEmbeddings or HuggingFaceInferenceEmbeddings here
// without touching any other code.
const ollamaEmbeddings = new OllamaEmbeddings({
  model: EMBEDDING_MODEL,
  baseUrl: OLLAMA_BASE_URL,
});

// ChatOllama wraps the Ollama chat/generate API. Swap to ChatOpenAI or
// ChatAnthropic here to change the backing LLM without touching the chain.
const llm = new ChatOllama({
  model: CHAT_MODEL,
  baseUrl: OLLAMA_BASE_URL,
  temperature: 0.2, // Low temperature for structured, deterministic Gherkin output
});

// Embed via LangChain so the embedding provider is swappable in one place.
// nomic-embed-text → 768 dimensions. Update VectorDB dimensions below if you
// switch to a different model.
async function embed(text) {
  const vector = await ollamaEmbeddings.embedQuery(text);
  return new Float32Array(vector);
}

// --- Domain Glossary ---
// Precise definitions for terms specific to your product. These are retrieved
// at generation time so the LLM uses language that matches your codebase and
// domain model, not generic e-commerce assumptions.
const glossaryTerms = [
  {
    term: "User",
    definition: "A registered member of the platform with a verified email address and an active session token.",
  },
  {
    term: "Guest",
    definition: "An unregistered visitor browsing the storefront without an account or session.",
  },
  {
    term: "Cart",
    definition: "A temporary, session-scoped collection of line items a user intends to purchase.",
  },
  {
    term: "Checkout",
    definition: "The multi-step flow covering cart review, shipping address entry, payment method selection, and order confirmation.",
  },
  {
    term: "Order",
    definition: "A confirmed purchase with a unique order ID, immutable line items, a status (pending/shipped/delivered/cancelled), and a payment record.",
  },
  {
    term: "Product",
    definition: "A purchasable item identified by SKU with a price, stock level, category, and description.",
  },
  {
    term: "Wishlist",
    definition: "A named, persistent list of products saved by a User for future purchase consideration.",
  },
  {
    term: "Discount Code",
    definition: "A case-insensitive alphanumeric code that reduces the order subtotal by a fixed amount or percentage, subject to expiry and minimum-spend rules.",
  },
  {
    term: "Return",
    definition: "A post-delivery request to send one or more line items back, triggering a refund or store credit after warehouse confirmation.",
  },
  {
    term: "Review",
    definition: "A 1–5 star rating with optional text feedback that a verified purchaser submits for a specific product.",
  },
  {
    term: "Stock Level",
    definition: "The current count of available units for a Product SKU. Zero stock makes the product unavailable for purchase.",
  },
  {
    term: "Password Reset",
    definition: "A self-service flow where a User requests a time-limited reset link sent to their registered email, then sets a new password.",
  },
];

// --- Existing BDD Step Definitions ---
// Steps your team has already implemented in test code (Cucumber, Playwright, etc.).
// The converter retrieves the most relevant ones and instructs the LLM to reuse
// them verbatim, so generated scenarios wire directly to existing step bindings.
const existingSteps = [
  // Auth
  { step: "Given I am logged in as {string}", type: "given", category: "auth", description: "Authenticate as a named user" },
  { step: "Given I am a guest user", type: "given", category: "auth", description: "Start session without authentication" },
  { step: "When I log in with email {string} and password {string}", type: "when", category: "auth", description: "Submit login credentials" },
  { step: "When I request a password reset for {string}", type: "when", category: "auth", description: "Trigger forgot-password flow for an email" },
  { step: "When I follow the password reset link", type: "when", category: "auth", description: "Navigate to the reset link from email" },
  { step: "When I set my new password to {string}", type: "when", category: "auth", description: "Submit new password on reset form" },
  { step: "Then I should be redirected to the dashboard", type: "then", category: "auth", description: "Assert post-login navigation" },
  { step: "Then I should see an error message {string}", type: "then", category: "auth", description: "Assert visible error text" },
  { step: "Then I should receive a password reset email", type: "then", category: "auth", description: "Assert email dispatch" },
  { step: "Then I should see a success message {string}", type: "then", category: "auth", description: "Assert visible success text" },

  // Cart
  { step: "Given I have {int} item(s) in my cart", type: "given", category: "cart", description: "Seed cart with N items" },
  { step: "Given my cart is empty", type: "given", category: "cart", description: "Ensure cart has no items" },
  { step: "When I add product {string} to my cart", type: "when", category: "cart", description: "Click add-to-cart for a product" },
  { step: "When I remove {string} from my cart", type: "when", category: "cart", description: "Remove a specific item from cart" },
  { step: "Then my cart should contain {int} item(s)", type: "then", category: "cart", description: "Assert cart item count" },
  { step: "Then I should see {string} in my cart", type: "then", category: "cart", description: "Assert a specific item is in cart" },

  // Checkout
  { step: "When I proceed to checkout", type: "when", category: "checkout", description: "Navigate from cart to checkout flow" },
  { step: "When I enter shipping address {string}", type: "when", category: "checkout", description: "Fill shipping address field" },
  { step: "When I select payment method {string}", type: "when", category: "checkout", description: "Choose payment option" },
  { step: "When I apply discount code {string}", type: "when", category: "checkout", description: "Enter and submit a promo code" },
  { step: "When I confirm my order", type: "when", category: "checkout", description: "Submit the final order" },
  { step: "Then I should see order confirmation with ID matching {string}", type: "then", category: "checkout", description: "Assert order confirmation page and ID pattern" },
  { step: "Then my order total should be {string}", type: "then", category: "checkout", description: "Assert the final displayed price" },
  { step: "Then I should see an invalid discount code error", type: "then", category: "checkout", description: "Assert promo code rejection message" },

  // Products
  { step: "Given the product {string} is in stock", type: "given", category: "product", description: "Set product stock level > 0" },
  { step: "Given the product {string} is out of stock", type: "given", category: "product", description: "Set product stock level to 0" },
  { step: "Then the add-to-cart button should be disabled", type: "then", category: "product", description: "Assert add-to-cart is not clickable" },
  { step: "Then I should see an out-of-stock label on {string}", type: "then", category: "product", description: "Assert unavailability indicator on product" },

  // Search
  { step: "When I search for {string}", type: "when", category: "search", description: "Enter search term and submit" },
  { step: "Then I should see {int} search result(s)", type: "then", category: "search", description: "Assert result count" },

  // Reviews
  { step: "When I leave a {int}-star review on {string}", type: "when", category: "review", description: "Submit a star rating for a product" },
  { step: "Then the product {string} should have an average rating of {string}", type: "then", category: "review", description: "Assert computed average rating" },
];

// --- Incoming Requirements ---
// Plain-language requirements, user stories, or acceptance criteria from your PM,
// BA, or design docs. These are what get converted to Gherkin scenarios.
const requirements = [
  {
    id: "REQ-001",
    title: "Password Reset Flow",
    spec: `Users should be able to reset their password when they forget it.
The user enters their registered email address on the forgot-password screen.
They receive a password reset link via email within a few minutes.
Clicking the link takes them to a form where they set a new password.
After success they see a confirmation message and can log in with the new password.
If the email is not registered, we still show a generic success message (security: no account enumeration).`,
  },
  {
    id: "REQ-002",
    title: "Checkout with Discount Code",
    spec: `A logged-in user with items in their cart can apply a discount code during checkout.
The discount is reflected in the order total before they confirm payment.
If the code is invalid or expired, an error message is shown and the total is unchanged.
After successful payment the user sees an order confirmation page with a unique order ID.
Cover both the happy path (valid code) and the sad path (invalid code).`,
  },
  {
    id: "REQ-003",
    title: "Out-of-Stock Product Handling",
    spec: `When a product has zero stock, it must not be purchasable.
The add-to-cart button should be visually disabled on the product page.
The product listing should display an out-of-stock label.
If a user somehow submits an add-to-cart request for an out-of-stock product
(e.g., stock ran out between page load and click), they should see a clear error
and the cart should remain unchanged.`,
  },
];

// --- LangChain BDD Generation Chain ---
// ChatPromptTemplate keeps the prompt version-controlled and makes variables explicit.
// Pipe it through the LLM and a StringOutputParser to get a plain string back.
const bddPrompt = ChatPromptTemplate.fromTemplate(`You are a BDD (Behavior-Driven Development) expert who writes precise Gherkin scenarios.

DOMAIN GLOSSARY — use these exact terms and definitions:
{glossaryContext}

EXISTING STEP DEFINITIONS — reuse these verbatim wherever they fit:
{stepsContext}

REQUIREMENT:
Title: {requirementTitle}
Spec:
{requirementSpec}

INSTRUCTIONS:
1. Write a Feature block followed by one or more Scenario blocks.
2. REUSE existing step definitions wherever they fit — copy the exact step text including parameter placeholders like {{string}} or {{int}}.
3. For any behavior not covered by existing steps, write new steps in the same style.
4. Use the domain glossary terms consistently and precisely.
5. Cover the happy path and all meaningful edge/sad paths described in the spec.
6. Keep scenarios focused: one behaviour per scenario.
7. Output Gherkin only — no prose, no code fences, no explanation.

OUTPUT:`);

const bddChain = bddPrompt.pipe(llm).pipe(new StringOutputParser());

async function main() {
  console.log("=== Requirements & Spec → BDD Converter ===\n");
  console.log(`Ollama base URL : ${OLLAMA_BASE_URL}`);
  console.log(`Embedding model : ${EMBEDDING_MODEL}  (via LangChain OllamaEmbeddings)`);
  console.log(`Chat model      : ${CHAT_MODEL}  (via LangChain ChatOllama)\n`);

  // --- Build the ruvector glossary index ---
  // A separate DB per collection keeps metadata schemas clean and search scopes
  // independent. You could also use a single DB with a `collection` metadata field.
  console.log("Building glossary index in ruvector...");
  const glossaryDB = new VectorDB({
    dimensions: 768, // nomic-embed-text output dimensionality
    distanceMetric: 'Cosine',
  });

  for (const item of glossaryTerms) {
    const vector = await embed(`${item.term}: ${item.definition}`);
    await glossaryDB.insert({
      vector,
      metadata: { term: item.term, definition: item.definition },
    });
  }
  console.log(`  Indexed ${glossaryTerms.length} glossary terms.\n`);

  // --- Build the ruvector step definitions index ---
  console.log("Building step definitions index in ruvector...");
  const stepsDB = new VectorDB({
    dimensions: 768,
    distanceMetric: 'Cosine',
  });

  for (const step of existingSteps) {
    // Embed both the step text and its description for richer semantic matching.
    // "proceed to payment" will match "When I proceed to checkout" because the
    // description "Navigate from cart to checkout flow" bridges the vocabulary gap.
    const vector = await embed(`${step.step} — ${step.description}`);
    await stepsDB.insert({
      vector,
      metadata: {
        step: step.step,
        type: step.type,
        category: step.category,
        description: step.description,
      },
    });
  }
  console.log(`  Indexed ${existingSteps.length} step definitions.\n`);
  console.log("---\n");

  // --- Convert each requirement to BDD ---
  for (const req of requirements) {
    console.log(`REQUIREMENT: [${req.id}] ${req.title}`);
    console.log(req.spec.trim().split('\n').map(l => `  ${l.trim()}`).join('\n'));
    console.log();

    // Embed the full spec text once; reuse for both DB searches
    const reqVector = await embed(req.spec);

    // Retrieve the most relevant glossary terms for this requirement.
    // k=6 gives the LLM enough domain context without flooding the prompt.
    const glossaryMatches = await glossaryDB.search({ vector: reqVector, k: 6 });
    const glossaryContext = glossaryMatches
      .map(m => `  - ${m.metadata?.term}: ${m.metadata?.definition}`)
      .join('\n');

    // Retrieve the most relevant existing steps.
    // k=10 casts a wide net; the LLM decides which ones actually apply.
    const stepsMatches = await stepsDB.search({ vector: reqVector, k: 10 });
    const stepsContext = stepsMatches
      .map(m => `  - [${m.metadata?.type.toUpperCase()}] ${m.metadata?.step}`)
      .join('\n');

    console.log(`  Retrieved ${glossaryMatches.length} glossary terms, ${stepsMatches.length} existing steps from ruvector`);
    console.log("  Generating BDD scenarios via LangChain ChatOllama...\n");

    // Invoke the LangChain chain: prompt → ChatOllama → StringOutputParser
    const gherkin = await bddChain.invoke({
      glossaryContext,
      stepsContext,
      requirementTitle: req.title,
      requirementSpec: req.spec.trim(),
    });

    // Print with consistent indentation
    console.log(gherkin.trim().split('\n').map(l => `  ${l}`).join('\n'));
    console.log("\n---\n");
  }

  console.log("=== Done ===");
}

main().catch(console.error);
