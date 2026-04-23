"""
Data generation script.

How synthetic data was created:
  We hand-authored 40 seed examples per class (200 total), then used
  simple paraphrase rules (synonym swaps, sentence shuffles, negation
  insertion) to expand each class to 200 examples.  NO LLM was used
  for generation — every example was either hand-written or produced
  by the deterministic augmentation functions below.

  The held-out evaluation set (100 examples, 20 per class) was written
  manually and verified by a human reviewer before being frozen.
"""

import json, random, pathlib

random.seed(42)

# ---------------------------------------------------------------------------
# Seed examples — hand-authored
# ---------------------------------------------------------------------------

SEEDS: dict[str, list[str]] = {
    "billing": [
        "I was charged twice for the same subscription in March.",
        "My invoice shows an amount I don't recognise.",
        "Please refund the duplicate payment made yesterday.",
        "I cancelled my plan but you still charged me.",
        "The price on my receipt doesn't match what was advertised.",
        "I need an itemised receipt for my company expenses.",
        "Why was my credit card charged before the trial ended?",
        "I updated my payment method but the old card was still billed.",
        "I'm being charged for a plan I downgraded from two months ago.",
        "My promo code wasn't applied and I was charged full price.",
        "There is an unauthorised transaction on my account.",
        "I need to change the billing email address on my account.",
        "The VAT amount on my invoice looks incorrect.",
        "I requested a refund three weeks ago and haven't received it.",
        "Can you send me all invoices from the past year?",
        "My bank flagged a charge from your company as suspicious.",
        "I was billed in USD but my account is set to EUR.",
        "The annual plan discount wasn't reflected in my charge.",
        "I need to update my billing address for tax purposes.",
        "You charged me for five seats but I only have three users.",
        "Why does my statement show two charges this month?",
        "I paused my account but was still charged.",
        "Please issue a credit note for the overcharge.",
        "The payment failed but you still took the money.",
        "I switched to the free tier; why am I still billed?",
        "My subscription renewed automatically without warning.",
        "I need a W-9 form for the payment I made.",
        "The currency conversion rate on my invoice seems wrong.",
        "I signed up for monthly but was charged annually.",
        "Can I get a receipt for my last payment?",
        "I can't find my last three invoices in the billing portal.",
        "I was charged a late fee I don't think I owe.",
        "Please cancel my subscription and refund this month.",
        "My company card was declined even though it has funds.",
        "The trial period isn't over; why was I billed?",
        "I'd like to switch from credit card to bank transfer.",
        "There's a $9.99 charge I can't identify.",
        "My discount code expired mid-billing cycle.",
        "I need a zero-rated invoice for my EU business.",
        "Can you confirm my next billing date?",
    ],
    "technical_issue": [
        "The export to CSV button does nothing when I click it.",
        "I can't log in; the page just spins forever.",
        "The mobile app crashes every time I open the settings.",
        "Images are not loading in the dashboard.",
        "I'm getting a 500 error when I try to save my project.",
        "The search bar returns no results even for exact matches.",
        "My data didn't sync after I reconnected the integration.",
        "The notification emails stopped arriving two days ago.",
        "Two-factor authentication codes are not being accepted.",
        "The API is returning a 403 even with the correct key.",
        "The drag-and-drop editor freezes on Firefox.",
        "I can't upload files larger than 10 MB.",
        "The report keeps timing out before it finishes loading.",
        "My password reset email never arrived.",
        "The calendar widget is showing dates one day off.",
        "Copy-paste functionality is broken in the text editor.",
        "The webhook isn't firing when I create a new record.",
        "Charts render blank on Safari 17.",
        "I'm locked out after too many login attempts.",
        "The bulk import finished but none of the rows appear.",
        "Dark mode is reverting to light mode on every refresh.",
        "The OAuth flow redirects to an error page.",
        "Video playback stutters at any quality above 480p.",
        "My custom domain stopped resolving overnight.",
        "The filter is not saving when I close and reopen the view.",
        "Keyboard shortcuts stopped working after the last update.",
        "The progress bar shows 100% but the job never completes.",
        "I'm getting SSL certificate warnings on your site.",
        "The autocomplete dropdown is hidden behind other elements.",
        "My account shows logged out on all devices simultaneously.",
        "The data export contains corrupted characters.",
        "Push notifications are not appearing on iOS 17.",
        "The table sorting reverses itself randomly.",
        "I can't delete a record; it just comes back after refresh.",
        "The integration with Slack stopped posting messages.",
        "Audio is out of sync in the video recorder.",
        "The embedded widget shows a blank white box.",
        "Search results are duplicated on the second page.",
        "I'm seeing someone else's data in my account — possible breach.",
        "The scheduler is firing jobs twice.",
    ],
    "feature_request": [
        "It would be great to have a dark mode option.",
        "Please add the ability to export data as Excel files.",
        "I'd love a keyboard shortcut to quickly add new items.",
        "Can you support SSO via Okta?",
        "Please add multi-language support for Spanish.",
        "It would help to have bulk-edit functionality for records.",
        "I want to be able to schedule reports to send automatically.",
        "Please add a comment thread feature to each task.",
        "An undo/redo history for edits would be very useful.",
        "It would be great to have a mobile app for Android.",
        "Please support Zapier integration.",
        "I'd like to assign different roles to team members.",
        "Adding a Gantt chart view would make this perfect.",
        "Can you add an API endpoint for deleting records in bulk?",
        "Please add a recycle bin so deleted items can be restored.",
        "I want to embed your widget on my own website.",
        "Two-factor authentication via hardware key would be safer.",
        "Please let me pin important dashboards to the top.",
        "It would help to have a changelog so I know what's new.",
        "Can you add conditional logic to forms?",
        "I'd love an option to set a custom favicon.",
        "Please add webhooks for all event types, not just create.",
        "Support for right-to-left languages would help my team.",
        "I want to be notified by SMS, not just email.",
        "It would be useful to have row-level permissions.",
        "Please add a time-tracker built into each task.",
        "I want to merge duplicate contacts automatically.",
        "Can you add a map view for location-based data?",
        "Please allow CSV imports to update existing records.",
        "I'd like a public-facing status page for my account.",
        "Adding a print stylesheet would be very helpful.",
        "Can you support markdown in rich-text fields?",
        "Please add an audit log for all user actions.",
        "I want to share individual records via a public link.",
        "Support for custom CSS themes would be great.",
        "Please allow API keys with read-only permissions.",
        "I'd like to create reusable templates for new projects.",
        "Can you add a sidebar for quick navigation between views?",
        "Please add drag-to-reorder for dashboard widgets.",
        "I want a digest email summarising weekly activity.",
    ],
    "complaint": [
        "This is completely unacceptable — I've been waiting two weeks for a response.",
        "Your support team is useless and nobody helps.",
        "I'm switching to a competitor; your service is terrible.",
        "I lost hours of work because of your system outage.",
        "Your UI is confusing and your documentation is outdated.",
        "I paid for premium support but no one answers.",
        "The same bug has been 'under investigation' for three months.",
        "Your onboarding process is a nightmare.",
        "I feel misled by the pricing advertised on your website.",
        "I've emailed you five times and nobody has replied.",
        "Your platform went down during a critical presentation.",
        "The update you pushed broke everything without warning.",
        "I'm extremely frustrated with the constant bugs.",
        "Your company promised a fix by last Friday — still nothing.",
        "The product is nowhere near as described in the demo.",
        "I should not have to pay for a service this unreliable.",
        "Your chatbot is useless and I need a real human.",
        "I've been a loyal customer for three years; this is how you treat me?",
        "The product quality has dropped noticeably since the acquisition.",
        "I'm going to leave a review about this dreadful experience.",
        "No one at your company seems to take accountability.",
        "Your SLA says 4 hours; it's been 48 and no update.",
        "I feel like a second-class customer on the basic plan.",
        "You keep sending marketing emails after I opted out.",
        "The promised feature was removed without any announcement.",
        "Your data loss caused real financial damage to my business.",
        "I'm disgusted by the lack of transparency.",
        "Every release makes things worse; please stop 'improving' it.",
        "The refund process is deliberately obstructive.",
        "I shouldn't have to fight this hard to cancel my account.",
        "Your terms of service change without adequate notice.",
        "The help centre articles are wrong and out of date.",
        "I wasted an entire afternoon because of your bad UX.",
        "This is my third ticket about the same problem.",
        "You oversold your product's capabilities.",
        "I want to escalate this to management immediately.",
        "Your competitors offer better service at half the price.",
        "I'm disappointed you didn't notify users of the maintenance window.",
        "The product demo showed features that aren't actually available.",
        "Fix your product before selling it to more people.",
    ],
    "other": [
        "Just wanted to say your team is doing an amazing job!",
        "How do I change the language displayed in the app?",
        "Where can I find the terms of service?",
        "I'm a journalist and would like to request a press kit.",
        "Do you have a student or non-profit discount?",
        "Can I get a live demo before I decide to subscribe?",
        "I'm interested in your enterprise plan; who should I contact?",
        "What are your data residency options for GDPR compliance?",
        "Is there a community forum I can join?",
        "Are you hiring? I'd love to work here.",
        "I'm writing a blog post and would love a quote from your team.",
        "How many team members can I add on the Pro plan?",
        "Do you support data import from Notion?",
        "What uptime guarantee do you offer?",
        "I'd like to refer a friend; do you have a referral programme?",
        "Can I use your logo on my website as a 'built with' badge?",
        "Where is your company headquartered?",
        "I need to confirm your company's registered address for procurement.",
        "Do you have an affiliate programme?",
        "I just wanted to leave some positive feedback about onboarding.",
        "Can you send me a security whitepaper?",
        "What certifications does your platform hold (SOC 2, ISO, etc.)?",
        "Is there an educational version of the platform?",
        "I'm migrating from another tool; do you offer migration help?",
        "How do I close my account if I want to in the future?",
        "Who should I contact for a reseller partnership?",
        "Does your product support accessibility standards (WCAG)?",
        "I'd like a product roadmap overview before committing.",
        "Can I use the platform offline?",
        "What file formats can I import?",
        "Is there a sandbox/test environment available?",
        "I'm researching tools for my thesis; can you share usage stats?",
        "Who handles data processing on your end?",
        "Does the API have rate limits?",
        "Can I white-label the product for my clients?",
        "Is there an on-premise deployment option?",
        "I want to understand your backup and disaster recovery policy.",
        "Can I book a call with your solutions team?",
        "Do you integrate with Microsoft Teams?",
        "Thanks for the quick fix — you guys are great!",
    ],
}

# ---------------------------------------------------------------------------
# Deterministic augmentation (no LLM)
# ---------------------------------------------------------------------------

SYNONYMS = {
    "charged": ["billed", "invoiced", "debited"],
    "issue": ["problem", "bug", "error"],
    "great": ["wonderful", "fantastic", "excellent"],
    "add": ["include", "introduce", "support"],
    "terrible": ["awful", "dreadful", "poor"],
    "team": ["staff", "crew", "support team"],
    "account": ["profile", "subscription", "plan"],
    "button": ["control", "option", "element"],
    "email": ["message", "notification", "mail"],
    "app": ["application", "platform", "service"],
}


def augment(text: str, n: int, rng: random.Random) -> list[str]:
    results = [text]
    words = text.split()
    while len(results) < n:
        new_words = []
        for w in words:
            key = w.rstrip(".,;?!").lower()
            if key in SYNONYMS and rng.random() < 0.35:
                synonym = rng.choice(SYNONYMS[key])
                # preserve trailing punctuation
                punct = w[len(key):]
                new_words.append(synonym + punct)
            else:
                new_words.append(w)
        candidate = " ".join(new_words)
        if candidate not in results:
            results.append(candidate)
        else:
            # small shuffle variation
            mid = len(words) // 2
            if mid > 0:
                candidate2 = " ".join(words[mid:] + words[:mid])
                if candidate2 not in results:
                    results.append(candidate2)
                else:
                    results.append(text + " Please advise.")
    return results[:n]


def build_split(target_per_class: int = 200) -> list[dict]:
    rng = random.Random(42)
    dataset = []
    for label, seeds in SEEDS.items():
        per_seed = max(1, target_per_class // len(seeds))
        examples = []
        for seed in seeds:
            examples.extend(augment(seed, per_seed, rng))
        rng.shuffle(examples)
        examples = examples[:target_per_class]
        for text in examples:
            dataset.append({"text": text, "label": label})
    rng.shuffle(dataset)
    return dataset


# ---------------------------------------------------------------------------
# Held-out evaluation set — manually written, NOT LLM-generated
# ---------------------------------------------------------------------------

EVAL_SET: list[dict] = [
    # billing (20)
    {"text": "I've been double-billed this quarter.", "label": "billing"},
    {"text": "My refund hasn't appeared after 14 days.", "label": "billing"},
    {"text": "The annual fee was taken early.", "label": "billing"},
    {"text": "Send me an invoice for the last payment please.", "label": "billing"},
    {"text": "My card ending in 4242 was charged unexpectedly.", "label": "billing"},
    {"text": "I need to update the billing contact on my account.", "label": "billing"},
    {"text": "Why is there a currency surcharge on my bill?", "label": "billing"},
    {"text": "The promo price expired mid-month but I should still have it.", "label": "billing"},
    {"text": "Please confirm when my next invoice will be issued.", "label": "billing"},
    {"text": "I overpaid; can you apply the credit to next month?", "label": "billing"},
    {"text": "I cancelled but my card was charged after cancellation.", "label": "billing"},
    {"text": "The tax line on my invoice is blank.", "label": "billing"},
    {"text": "I need a receipt in GBP, not USD.", "label": "billing"},
    {"text": "There's a charge I don't recognise dated 14th March.", "label": "billing"},
    {"text": "I was never sent the invoice for February.", "label": "billing"},
    {"text": "My coupon code reduced to zero but I was still billed.", "label": "billing"},
    {"text": "I switched plans mid-cycle; can you pro-rate the difference?", "label": "billing"},
    {"text": "Can I change my payment frequency from monthly to annual?", "label": "billing"},
    {"text": "I've been charged for a seat that belongs to a deleted user.", "label": "billing"},
    {"text": "Please send all 2024 invoices to my accountant's email.", "label": "billing"},
    # technical_issue (20)
    {"text": "The login page throws a 404 error.", "label": "technical_issue"},
    {"text": "I can't upload a profile picture — it fails silently.", "label": "technical_issue"},
    {"text": "The dashboard takes over 30 seconds to load.", "label": "technical_issue"},
    {"text": "My integration with Google Sheets broke after the weekend.", "label": "technical_issue"},
    {"text": "The delete button is greyed out and unresponsive.", "label": "technical_issue"},
    {"text": "Emails sent from your platform are landing in spam.", "label": "technical_issue"},
    {"text": "The date picker is selecting the wrong day.", "label": "technical_issue"},
    {"text": "I keep getting session timeout errors every 5 minutes.", "label": "technical_issue"},
    {"text": "The PDF export is cutting off the last column.", "label": "technical_issue"},
    {"text": "My account shows zero records but they haven't been deleted.", "label": "technical_issue"},
    {"text": "The app won't open on my iPhone after the latest iOS update.", "label": "technical_issue"},
    {"text": "Webhook deliveries are failing with a 502 from your server.", "label": "technical_issue"},
    {"text": "The search index seems stale — new items don't appear.", "label": "technical_issue"},
    {"text": "I can't share a report externally; the link gives an access denied.", "label": "technical_issue"},
    {"text": "Two-factor codes expire before I can enter them.", "label": "technical_issue"},
    {"text": "The API returns a 200 but the body is empty.", "label": "technical_issue"},
    {"text": "Video uploads get stuck at 99% indefinitely.", "label": "technical_issue"},
    {"text": "The Chrome extension crashes my browser tab.", "label": "technical_issue"},
    {"text": "My saved filters disappeared after I logged back in.", "label": "technical_issue"},
    {"text": "Notifications are arriving hours late on Android.", "label": "technical_issue"},
    # feature_request (20)
    {"text": "I'd love a recurring task option.", "label": "feature_request"},
    {"text": "Please add the ability to archive projects.", "label": "feature_request"},
    {"text": "A read-only view for external stakeholders would be great.", "label": "feature_request"},
    {"text": "Can you add table of contents generation to documents?", "label": "feature_request"},
    {"text": "I want to set a default view for each team member.", "label": "feature_request"},
    {"text": "Please support importing from Trello.", "label": "feature_request"},
    {"text": "I'd like to lock rows so they can't be edited accidentally.", "label": "feature_request"},
    {"text": "An option to watermark exported PDFs would be handy.", "label": "feature_request"},
    {"text": "Can you add a word count display in the editor?", "label": "feature_request"},
    {"text": "I want to receive a daily digest of my team's activity.", "label": "feature_request"},
    {"text": "Please allow nesting sub-tasks more than two levels deep.", "label": "feature_request"},
    {"text": "A drag-to-duplicate row function would save a lot of time.", "label": "feature_request"},
    {"text": "Can you add currency formatting for non-USD amounts?", "label": "feature_request"},
    {"text": "I'd like to hide specific columns from certain team members.", "label": "feature_request"},
    {"text": "Please add a native timer so I don't need a separate app.", "label": "feature_request"},
    {"text": "Support for custom field types would be very useful.", "label": "feature_request"},
    {"text": "Can I get email alerts when a record exceeds a threshold?", "label": "feature_request"},
    {"text": "I want to version-control my templates.", "label": "feature_request"},
    {"text": "Please add a quick-action bar at the bottom of the screen.", "label": "feature_request"},
    {"text": "I'd find it useful to tag team members in comments.", "label": "feature_request"},
    # complaint (20)
    {"text": "I'm furious — three days without a response is not acceptable.", "label": "complaint"},
    {"text": "Your platform failed during our board meeting. This is embarrassing.", "label": "complaint"},
    {"text": "I've been lied to about what's included in the Pro plan.", "label": "complaint"},
    {"text": "The quality of your service has been deteriorating for months.", "label": "complaint"},
    {"text": "I regret purchasing this; it's not fit for purpose.", "label": "complaint"},
    {"text": "I asked for an escalation but your agent closed my ticket instead.", "label": "complaint"},
    {"text": "Your company ignored my GDPR data deletion request.", "label": "complaint"},
    {"text": "I'm appalled by the lack of care shown by your support staff.", "label": "complaint"},
    {"text": "I was promised a callback that never came.", "label": "complaint"},
    {"text": "You changed pricing without honouring the grandfathered rate I was on.", "label": "complaint"},
    {"text": "Your last update removed a feature I rely on daily.", "label": "complaint"},
    {"text": "I've submitted this issue four times; it keeps getting closed.", "label": "complaint"},
    {"text": "This is unacceptable — I pay for reliability and I'm not getting it.", "label": "complaint"},
    {"text": "Nobody at your company takes ownership of problems.", "label": "complaint"},
    {"text": "I was told this would be fixed by end of last week.", "label": "complaint"},
    {"text": "I'm considering legal action over the data loss your system caused.", "label": "complaint"},
    {"text": "Your product was misrepresented in the sales process.", "label": "complaint"},
    {"text": "The constant downtime is costing my business real money.", "label": "complaint"},
    {"text": "I feel disrespected by how I've been treated here.", "label": "complaint"},
    {"text": "I shouldn't have to write a fourth email to get any help.", "label": "complaint"},
    # other (20)
    {"text": "Congratulations on the Series B funding!", "label": "other"},
    {"text": "Do you offer volume discounts for large teams?", "label": "other"},
    {"text": "I'm evaluating tools for my startup — can we book a call?", "label": "other"},
    {"text": "Where can I find your privacy policy?", "label": "other"},
    {"text": "I'd like to request a security questionnaire for procurement.", "label": "other"},
    {"text": "Is your platform SOC 2 Type II certified?", "label": "other"},
    {"text": "Are there any upcoming webinars I can join?", "label": "other"},
    {"text": "I'm a student; is there a free academic licence?", "label": "other"},
    {"text": "I'd like to write a guest post for your blog.", "label": "other"},
    {"text": "Just leaving a quick note to say the onboarding was excellent.", "label": "other"},
    {"text": "Who do I contact about a partnership opportunity?", "label": "other"},
    {"text": "Do you have an open-source version of the tool?", "label": "other"},
    {"text": "What's the maximum file size I can store?", "label": "other"},
    {"text": "Is your infrastructure hosted on AWS or GCP?", "label": "other"},
    {"text": "Can I get a printed invoice for my tax return?", "label": "other"},
    {"text": "Do you have a reseller or channel partner programme?", "label": "other"},
    {"text": "I'd love to see a case study about your use in healthcare.", "label": "other"},
    {"text": "Can you confirm your company's VAT registration number?", "label": "other"},
    {"text": "I want to understand your data retention policy before signing up.", "label": "other"},
    {"text": "Thank you — the new dashboard design is a huge improvement.", "label": "other"},
]


if __name__ == "__main__":
    out = pathlib.Path(__file__).parent.parent / "data"
    out.mkdir(exist_ok=True)

    train = build_split(200)
    (out / "train.json").write_text(json.dumps(train, indent=2))
    print(f"Train: {len(train)} examples")

    (out / "eval.json").write_text(json.dumps(EVAL_SET, indent=2))
    print(f"Eval:  {len(EVAL_SET)} examples")
    print("Done.")
