# Voice-generation

## বাংলা ভয়েস ক্লোন — F5-TTS OpenBible Bengali (GitHub Actions, CPU-only)

[Hugging Face `multilingual-tts/F5-TTS-OpenBible-Bengali`](https://huggingface.co/multilingual-tts/F5-TTS-OpenBible-Bengali) মডেল ব্যবহার করে GitHub Actions-এর ফ্রি CPU রানারে বাংলা zero-shot ভয়েস ক্লোন করা যায়। GPU, API key বা paid সার্ভিস লাগে না।

### কীভাবে ভয়েস বানাবেন

1. রিপোর **Actions** ট্যাবে যান → বাঁ পাশে **Generate Bengali Voice (OpenBible F5-TTS, CPU)** workflow সিলেক্ট করুন।
2. **Run workflow** বাটনে ক্লিক করে ফর্মটি পূরণ করুন:
   - **text**: যে বাংলা টেক্সট পড়ে শোনাতে চান (বড় টেক্সট পেস্ট করা যাবে; স্ক্রিপ্ট নিজে বাক্য ধরে ভাগ করে নেবে)।
   - **ref_text**: রেফারেন্স অডিওতে ঠিক যা বলা আছে, তার হুবহু ট্রান্সক্রিপ্ট। খালি রাখলে রিপোর `ref_text.txt` ব্যবহৃত হবে।
   - **nfe_step**: `16` (ডিফল্ট) বা `32`।
   - **speed**: `1.0` = স্বাভাবিক গতি (বেশি দিলে দ্রুত, কম দিলে ধীর)।
   - **output_name**: আউটপুট ফাইলের নাম, ডিফল্ট `output`।
3. **Run workflow** দিয়ে শুরু করুন। প্রথমবার মডেল ডাউনলোড হয় বলে একটু বেশি সময় লাগতে পারে; পরেরবার cache থেকে লোড হবে।
4. রান শেষ হলে নিচের **Artifacts** সেকশন থেকে `output_name`-এর zip ডাউনলোড করুন — ভেতরে `.wav` (24kHz) পাবেন।

### রেফারেন্স অডিও (ref.wav) কেমন হতে হবে

- দৈর্ঘ্য **৫–১০ সেকেন্ড**, পরিষ্কার বাংলা কথোপকথন; ব্যাকগ্রাউন্ডে মিউজিক/নয়েজ না থাকাই ভালো।
- একটানা, স্বাভাবিক গতিতে এক বাক্য/দুই বাক্য বলা ক্লিপ সবচেয়ে ভালো কাজ করে।
- ডিফল্ট হিসেবে রিপোর **`ref_audio/sample.wav`** ব্যবহৃত হয়, যার ট্রান্সক্রিপ্ট `ref_text.txt`-এ আছে। নিজের ভয়েস ব্যবহার করতে চাইলে আপনার ক্লিপটি `ref_audio/sample.wav` হিসেবে রিপোতে আপলোড করে (অথবা workflow-এ নতুন পাথ দিয়ে) তার হুবহু ট্রান্সক্রিপ্ট `ref_text` ইনপুটে দিন — **ট্রান্সক্রিপ্ট হুবহু মেলা জরুরি**, নইলে ক্লোনের কোয়ালিটি খারাপ হবে।

### nfe_step 16 বনাম 32

- **16**: দ্রুত জেনারেট হয় — CPU রানারে দৈনন্দিন কাজের জন্য এটাই ডিফল্ট।
- **32**: ডাবল denoising step, তাই আউটপুট সাধারণত একটু পরিষ্কার/ভালো কোয়ালিটির, কিন্তু CPU-তে সময় প্রায় **দ্বিগুণ** লাগে।
- লম্বা টেক্সটের ক্ষেত্রে প্রতি chunk-এ কত সেকেন্ড লাগল তা রানের লগে দেখা যাবে (`chunk i/N: ... generated in Xs`) — সেখান থেকে নিজের টেক্সটের আনুমানিক মোট সময় বের করা যাবে।

### নোট

- সংখ্যা (ইংরেজি 0-9 বা বাংলা ০-৯) স্বয়ংক্রিয়ভাবে বাংলায় কথায় রূপান্তর হয় (যেমন `2026` → "দুই হাজার ছাব্বিশ"); emoji ও অপ্রয়োজনীয় সিম্বল বাদ দেওয়া হয়, কারণ মডেলটি character-level vocab ব্যবহার করে।
- লম্বা টেক্সট একবারে জেনারেট না করে বাক্য ধরে (সর্বোচ্চ ১৫০ ক্যারেক্টার/chunk) জেনারেট করে শেষে 0.15 সেকেন্ড crossfade দিয়ে জোড়া দেওয়া হয়।
- Locally চালাতে চাইলে: `pip install -r requirements.txt` করে `python generate.py --text-file YOUR_TEXT.txt --ref-audio ref_audio/sample.wav --ref-text "..." --output out.wav` (CPU-only, GPU লাগে না)।

## বিকল্প পাইপলাইন — MMS-TTS-Ben + OpenVoice v2 (CPU, হালকা ও দ্রুত)

F5-TTS OpenBible মডেলের আউটপুট অস্পষ্ট হলে এই পাইপলাইন ব্যবহার করুন:

1. **facebook/mms-tts-ben** (Meta VITS) দিয়ে বাংলা টেক্সট থেকে পরিষ্কার বেস অডিও তৈরি হয়।
2. **OpenVoice v2** ToneColorConverter সেই অডিওকে `ref_audio/sample.wav`-এর কণ্ঠে রূপান্তর করে।

ব্যবহার: Actions ট্যাবে **Generate Bengali Voice (MMS + OpenVoice v2, CPU)** workflow → Run workflow → টেক্সট দিন → artifact থেকে wav (22.05kHz) ডাউনলোড করুন। নিজের ভয়েস চাইলে `ref_audio/sample.wav` বদলে নিজের ৫–১০ সেকেন্ডের পরিষ্কার ক্লিপ রাখুন (এই পাইপলাইনে ref_text লাগে না)। Dependencies আলাদা ফাইলে: `requirements-openvoice.txt` (OpenVoice upstream-এর পুরোনো pin গুলোর কারণে `--no-deps` দিয়ে install হয়)।

## আরেকটি বেস অপশন — Bangladeshi Bangla VITS (female/male)

`bangla-speech-processing/bangla_tts_female` ও `bangla_tts_male` (Coqui VITS, 22.05kHz) সরাসরি শুনে যাচাই করার জন্য আলাদা workflow আছে: Actions → **Generate Bengali Voice (Bangla VITS female/male, CPU)** → voice বেছে টেক্সট দিন। এই দুইটা নির্দিষ্ট বক্তার বেস ভয়েস (ক্রোনিং নয়);Dependencies: `requirements-bangla-vits.txt` (Coqui `TTS==0.22.0`)।
