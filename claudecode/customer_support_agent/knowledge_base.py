"""
Customer Support Agent - Knowledge Base with TF-IDF FAQ Vector Store.
Contains 30 FAQ entries plus a TF-IDF based search engine.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# 30 FAQ entries across billing, accounts, passwords, refunds, shipping,
# products, technical issues, and policies.
# ---------------------------------------------------------------------------

FAQS = [
    # --- Billing (6) ---
    {
        "category": "billing",
        "question": "How do I view my billing history?",
        "answer": "To view your billing history, log into your account, go to Settings, then select 'Billing & Payments'. You will see a chronological list of all past invoices and payments."
    },
    {
        "category": "billing",
        "question": "What payment methods do you accept?",
        "answer": "We accept Visa, Mastercard, American Express, Discover, PayPal, and Apple Pay. All transactions are processed securely through our PCI-compliant payment gateway."
    },
    {
        "category": "billing",
        "question": "Why was I charged twice?",
        "answer": "Duplicate charges are rare but can occur due to a temporary authorization hold. Most duplicate authorizations expire within 3-5 business days. If the charge remains after 5 business days, please contact support so we can investigate."
    },
    {
        "category": "billing",
        "question": "Can I change my billing cycle?",
        "answer": "Yes, you can change your billing cycle from monthly to annual (or vice versa) in your account settings under 'Subscription' → 'Change Plan'. Annual plans save you 20% compared to monthly billing."
    },
    {
        "category": "billing",
        "question": "How do I update my credit card information?",
        "answer": "Go to Settings → Billing & Payments → Payment Methods. You can add a new card, remove an existing one, or set a default payment method. Changes take effect immediately for future charges."
    },
    {
        "category": "billing",
        "question": "Do you offer discounts for non-profit organizations?",
        "answer": "Yes, we offer a 15% discount for verified non-profit organizations. Please contact our sales team with your non-profit verification documents to apply the discount to your account."
    },
    # --- Account (6) ---
    {
        "category": "account",
        "question": "How do I create an account?",
        "answer": "Visit our signup page at https://example.com/signup and enter your email address, create a password, and fill in your profile details. You'll receive a verification email to activate your account."
    },
    {
        "category": "account",
        "question": "How do I delete my account?",
        "answer": "To delete your account, go to Settings → Account → Delete Account. Please note that account deletion is permanent and cannot be undone. All your data will be removed within 30 days."
    },
    {
        "category": "account",
        "question": "How do I update my email address?",
        "answer": "You can update your email in Settings → Account → Email. A verification link will be sent to your new email address. Your login credentials will remain active until the new email is verified."
    },
    {
        "category": "account",
        "question": "Can I have multiple users on one account?",
        "answer": "Yes, our Team plan supports up to 10 users under one account. Each user has their own login credentials and customizable permissions. You can manage users from Settings → Team Management."
    },
    {
        "category": "account",
        "question": "How do I export my account data?",
        "answer": "You can request a data export from Settings → Privacy → Export Data. We will prepare a ZIP file containing your account data in JSON format within 48 hours and notify you via email when it's ready."
    },
    {
        "category": "account",
        "question": "What happens to my account if I don't log in for a long time?",
        "answer": "Free accounts that remain inactive for 12 months may be marked as dormant. You can reactivate at any time by logging in. Premium accounts remain active as long as the subscription is active."
    },
    # --- Password (5) ---
    {
        "category": "password",
        "question": "How do I reset my password?",
        "answer": "Click 'Forgot Password' on the login page, enter your registered email address, and we'll send you a password reset link. The link expires after 1 hour for security reasons."
    },
    {
        "category": "password",
        "question": "What are the password requirements?",
        "answer": "Passwords must be at least 8 characters long and include at least one uppercase letter, one lowercase letter, one number, and one special character. We recommend using a passphrase for better security."
    },
    {
        "category": "password",
        "question": "How do I change my password?",
        "answer": "Log into your account, go to Settings → Security → Change Password. You'll need to enter your current password and then your new password twice for confirmation."
    },
    {
        "category": "password",
        "question": "I forgot my password and my recovery email is outdated.",
        "answer": "If you cannot access your recovery email, please contact support with proof of account ownership (such as your account creation date, last login date, or previous payment details). We can manually verify your identity and help you regain access."
    },
    {
        "category": "password",
        "question": "Can I use a password manager with your site?",
        "answer": "Yes, our site is fully compatible with all major password managers including LastPass, 1Password, Dashlane, Bitwarden, and browser-based managers like Chrome and Safari's built-in solutions."
    },
    # --- Refund (5) ---
    {
        "category": "refund",
        "question": "What is your refund policy?",
        "answer": "We offer a 30-day money-back guarantee for all new subscriptions. If you are not satisfied, contact support within 30 days of purchase for a full refund. Refunds are processed within 5-10 business days."
    },
    {
        "category": "refund",
        "question": "How long do refunds take to process?",
        "answer": "Refunds are typically processed within 5-10 business days after approval. The time for the funds to appear in your account depends on your payment method and financial institution."
    },
    {
        "category": "refund",
        "question": "Can I get a refund after the 30-day period?",
        "answer": "Refunds after the 30-day period are handled on a case-by-case basis. Please contact our support team with details about your situation, and we will review your request for a possible pro-rated refund."
    },
    {
        "category": "refund",
        "question": "How do I request a refund?",
        "answer": "To request a refund, go to Settings → Billing → Request Refund, or contact our support team directly. Please include your account email and the reason for the refund request."
    },
    {
        "category": "refund",
        "question": "Do you offer partial refunds?",
        "answer": "Yes, we offer pro-rated partial refunds for annual subscriptions. The refund amount is calculated based on the unused portion of your subscription term, minus a small processing fee."
    },
    # --- Shipping (5) ---
    {
        "category": "shipping",
        "question": "What are your shipping options?",
        "answer": "We offer Standard (5-7 business days, free on orders over $50), Expedited (2-3 business days, $8.99), and Express (next business day, $15.99) shipping options. International shipping is available for an additional fee."
    },
    {
        "category": "shipping",
        "question": "Do you ship internationally?",
        "answer": "Yes, we ship to over 50 countries worldwide. International shipping rates vary by destination. Please note that customs duties and import taxes are the responsibility of the recipient."
    },
    {
        "category": "shipping",
        "question": "How can I track my order?",
        "answer": "Once your order is shipped, you will receive a confirmation email with a tracking number. You can also track your order from your account dashboard under Orders → Track Shipment."
    },
    {
        "category": "shipping",
        "question": "What if my package is lost or damaged?",
        "answer": "If your package is lost or arrives damaged, please contact support within 7 days of the expected delivery date. We will file a claim with the carrier and send you a replacement at no additional cost."
    },
    {
        "category": "shipping",
        "question": "Can I change my shipping address after placing an order?",
        "answer": "You can modify the shipping address within 1 hour of placing the order by going to Orders → Edit Shipping. After that window, please contact support and we will try to update the address before dispatch."
    },
    # --- Products (3) ---
    {
        "category": "products",
        "question": "What products do you offer?",
        "answer": "We offer a suite of productivity software including: TaskManager Pro (project management), TeamCollab (team communication), DataViz Studio (analytics dashboard), and SecureVault (password manager). Each product is available in Basic, Pro, and Enterprise tiers."
    },
    {
        "category": "products",
        "question": "Do you offer a free trial?",
        "answer": "Yes, all our products come with a 14-day free trial with full feature access. No credit card is required for the trial period. At the end of 14 days, your account will automatically convert to the free tier unless you choose a paid plan."
    },
    {
        "category": "products",
        "question": "Can I switch between products or plans?",
        "answer": "Yes, you can upgrade, downgrade, or switch between products at any time. Upgrades take effect immediately, and you will be charged the prorated difference. Downgrades take effect at the start of the next billing cycle."
    },
    # --- Technical (4) ---
    {
        "category": "technical",
        "question": "Which browsers do you support?",
        "answer": "We officially support the latest two versions of Chrome, Firefox, Safari, and Edge. Our application works best on modern browsers with JavaScript enabled. Internet Explorer is not supported."
    },
    {
        "category": "technical",
        "question": "Your site is not loading properly. What should I do?",
        "answer": "First, try clearing your browser cache and cookies. If the issue persists, try a different browser or disable browser extensions. If you're still experiencing problems, check our status page at status.example.com for known outages."
    },
    {
        "category": "technical",
        "question": "How do I integrate your API with my application?",
        "answer": "Our REST API documentation is available at https://docs.example.com/api. You will need an API key, which can be generated from Settings → Developer → API Keys. We offer client libraries for Python, JavaScript, Ruby, and Java."
    },
    {
        "category": "technical",
        "question": "How do you protect my data?",
        "answer": "We use AES-256 encryption at rest and TLS 1.3 for data in transit. Our infrastructure is SOC 2 Type II certified and GDPR-compliant. Regular security audits and penetration tests are conducted by third-party firms."
    },
    # --- Policies (1) ---
    {
        "category": "policies",
        "question": "What is your privacy policy?",
        "answer": "We collect only the data necessary to provide our services. We never sell your personal data to third parties. You can view our full privacy policy at https://example.com/privacy. Data retention follows GDPR guidelines."
    },
]


class FAQVectorStore:
    """TF-IDF based vector store for FAQ retrieval."""

    def __init__(self, faqs=None):
        self.faqs = faqs or FAQS
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
        )
        self._corpus = self._build_corpus()
        self._tfidf_matrix = None
        self._index()

    def _build_corpus(self):
        """Combine question and answer text for each FAQ for retrieval."""
        corpus = []
        for faq in self.faqs:
            text = f"{faq['question']} {faq['answer']}"
            corpus.append(text)
        return corpus

    def _index(self):
        """Build the TF-IDF matrix from the FAQ corpus."""
        self._tfidf_matrix = self.vectorizer.fit_transform(self._corpus)

    def search(self, query, top_k=5):
        """
        Search the FAQ corpus using cosine similarity.

        Args:
            query: The user's question string.
            top_k: Maximum number of results to return.

        Returns:
            List of dicts with keys: question, answer, category, score.
            Sorted by descending similarity score.
        """
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        # Get top-k indices sorted by score descending
        top_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score > 0.0:
                faq = self.faqs[idx]
                results.append({
                    "question": faq["question"],
                    "answer": faq["answer"],
                    "category": faq["category"],
                    "score": round(score, 4),
                })
        return results

    def get_all_faqs(self):
        """Return all FAQs (for reference / evaluation)."""
        return list(self.faqs)


# ---------------------------------------------------------------------------
# Singleton instance (created once at import time)
# ---------------------------------------------------------------------------
_vector_store = None


def get_vector_store():
    """Return a singleton FAQVectorStore instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = FAQVectorStore()
    return _vector_store


# Quick self-test when run directly
if __name__ == "__main__":
    store = get_vector_store()
    print(f"Indexed {len(store.faqs)} FAQs.")
    query = "How do I reset my password?"
    results = store.search(query, top_k=3)
    print(f"\nQuery: {query}")
    for r in results:
        print(f"  [{r['category']}] {r['question']} (score={r['score']:.4f})")
    print("\nAll FAQs loaded successfully.")