"""
data/generate_more_json.py

Generates an additional 100 teacher JSON examples (20 per task type)
and APPENDS them to the existing teacher_json_dataset.jsonl file.

Run this multiple times to build up a larger dataset:
  python data/generate_more_json.py --config config.yaml  # run 1
  python data/generate_more_json.py --config config.yaml  # run 2
  ...

Because temperature > 0, each run produces different outputs even on
the same prompts. After all generation runs complete, run:
  python data/split_dataset.py --config config.yaml
to re-split the full dataset into train/eval sets.

Usage:
    python data/generate_more_json.py --config config.yaml
"""

import json
import yaml
import argparse
import re
import time
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI


# ── 20 prompts per task type = 100 per run ────────────────────────────────────

TASK_PROMPTS = {

    "json_extraction": [
        {"instruction": "Extract all named entities from the following text and return them as a JSON object with keys 'people', 'organizations', and 'locations'. Each key should map to a list of strings.", "input": "Apple CEO Tim Cook announced yesterday that the company will open a new campus in Austin, Texas. The project is being led by Lisa Jackson and was discussed with Mayor Steve Adler."},
        {"instruction": "Extract the product details from the following review and return a JSON object with keys: 'product_name', 'rating' (integer 1-5), 'pros' (list), 'cons' (list).", "input": "I bought the Sony WH-1000XM5 headphones last month. Sound quality is incredible and the noise cancelling is top-notch. Battery lasts forever. Only downsides are the price and the case is a bit bulky."},
        {"instruction": "Parse the following job posting and extract a JSON object with keys: 'job_title', 'company', 'location', 'salary_range', 'required_skills' (list), 'experience_years' (integer).", "input": "Senior Python Developer at DataCorp — Remote, US. $130k-$160k/year. We need 5+ years experience. Must know Python, SQL, and AWS. Docker and Kubernetes a plus."},
        {"instruction": "Extract all dates and associated events from the text below. Return a JSON array where each element has keys 'date' and 'event'.", "input": "The project kicked off on March 1st with an initial planning meeting. On April 15, the first prototype was completed. Testing ran from May 3 to May 20, and the final launch occurred on June 1st."},
        {"instruction": "Extract invoice details from the following text and return a JSON object with keys: 'invoice_number', 'vendor', 'amount' (float), 'currency', 'due_date', 'line_items' (list of objects with 'description' and 'price').", "input": "Invoice #INV-2024-0892 from Acme Supplies. Due: 2024-08-15. Items: Office chairs x5 @ $299.99 each, Standing desk x2 @ $549.00 each. Total: $2598.95 USD."},
        {"instruction": "Extract all medication information from the following clinical note and return a JSON array. Each element should have keys: 'medication', 'dose', 'frequency', 'route'.", "input": "Patient is prescribed Metformin 500mg twice daily orally, Lisinopril 10mg once daily orally, and Atorvastatin 20mg once nightly orally."},
        {"instruction": "Extract contact information from the following business card text and return a JSON object with keys: 'name', 'title', 'company', 'email', 'phone', 'website'.", "input": "John Martinez, Senior Account Executive, Vertex Solutions Inc. Email: j.martinez@vertexsolutions.com Phone: (512) 555-0192 www.vertexsolutions.com"},
        {"instruction": "Extract all financial figures from the following earnings report excerpt and return a JSON object with keys: 'revenue', 'net_income', 'eps', 'yoy_growth_percent', 'currency'.", "input": "Q3 2024 Results: Total revenue reached $4.2 billion, up 12% year-over-year. Net income was $830 million. Earnings per share came in at $1.47. All figures in USD."},
        {"instruction": "Parse the following recipe and extract a JSON object with keys: 'dish_name', 'prep_time_minutes' (integer), 'cook_time_minutes' (integer), 'servings' (integer), 'ingredients' (list of strings), 'cuisine'.", "input": "Classic Spaghetti Carbonara (serves 4). Prep: 10 minutes. Cook: 20 minutes. Italian cuisine. You'll need: 400g spaghetti, 200g pancetta, 4 eggs, 100g Pecorino Romano, black pepper, salt."},
        {"instruction": "Extract all action items from the following meeting notes and return a JSON array where each element has keys: 'task', 'owner', 'due_date'.", "input": "Meeting Notes - Dec 5: Sarah will update the project timeline by Dec 10. Mike needs to send the budget report to finance by end of week. The team agreed that Lisa will schedule the client demo for Dec 15."},
        {"instruction": "Extract vehicle information from the following insurance claim and return a JSON object with keys: 'make', 'model', 'year' (integer), 'vin', 'license_plate', 'color'.", "input": "Claim #CL-88421: 2019 Honda Civic, silver, VIN: 2HGFC2F59KH123456, license plate: TXB-4821. Incident occurred on I-35 northbound."},
        {"instruction": "Extract all technical specifications from the following product description and return a JSON object with appropriate keys and values.", "input": "The UltraBook Pro 15 features an Intel Core i9-13900H processor, 32GB DDR5 RAM, 1TB NVMe SSD, 15.6-inch 4K OLED display at 120Hz, NVIDIA RTX 4070 GPU, and a 86Wh battery."},
        {"instruction": "Extract flight information from the following itinerary text and return a JSON object with keys: 'flight_number', 'departure_city', 'arrival_city', 'departure_time', 'arrival_time', 'airline', 'seat'.", "input": "Your flight AA2847 departs Dallas/Fort Worth (DFW) at 08:45 AM and arrives at John F. Kennedy (JFK) at 1:22 PM. Operated by American Airlines. Seat 14A."},
        {"instruction": "Extract all hyperlinks from the following HTML snippet and return a JSON array where each element has keys: 'text' and 'url'.", "input": "<p>Visit our <a href='https://example.com/about'>About Page</a> or check out our <a href='https://example.com/products'>Products</a>. For support, go to <a href='https://support.example.com'>Help Center</a>.</p>"},
        {"instruction": "Extract the key terms and their definitions from the following glossary text. Return a JSON array where each element has keys: 'term' and 'definition'.", "input": "API: An interface that allows different software systems to communicate. REST: An architectural style for designing networked applications using HTTP. JSON: A lightweight data interchange format based on JavaScript object syntax."},
        {"instruction": "Extract weather data from the following forecast text and return a JSON object with keys: 'city', 'date', 'high_temp_f', 'low_temp_f', 'condition', 'humidity_percent', 'wind_mph'.", "input": "San Antonio, TX — Thursday, April 10: High of 84°F, low of 62°F. Partly cloudy skies. Humidity at 55%. Winds from the south at 12 mph."},
        {"instruction": "Extract all error entries from the following log file snippet and return a JSON array. Each element should have keys: 'timestamp', 'level', 'message'.", "input": "[2024-03-15 09:12:34] ERROR: Database connection timeout after 30s\n[2024-03-15 09:12:35] INFO: Retrying connection\n[2024-03-15 09:12:38] ERROR: Max retries exceeded\n[2024-03-15 09:12:39] CRITICAL: Service unavailable"},
        {"instruction": "Extract the shipping address from the following order confirmation email and return a JSON object with keys: 'name', 'street', 'city', 'state', 'zip', 'country'.", "input": "Thank you for your order! Your items will be shipped to: Jane Smith, 4821 Riverwalk Drive, Apt 3B, San Antonio, TX 78201, United States."},
        {"instruction": "Extract all commit information from the following git log output and return a JSON array. Each element should have keys: 'hash', 'author', 'date', 'message'.", "input": "a3f9c12 - Alice Chen, 2024-04-01: Fix authentication bug\nb2e8d45 - Bob Kim, 2024-04-01: Add user profile endpoint\nc1d7e89 - Alice Chen, 2024-03-31: Update dependencies"},
        {"instruction": "Extract all survey responses from the following text and return a JSON array. Each element should have keys: 'question_id', 'question', 'answer', 'rating' (integer or null if not applicable).", "input": "Q1: How satisfied are you with our service? Rating: 4/5. Q2: Would you recommend us to a friend? Answer: Yes, definitely. Q3: Any additional comments? Answer: The onboarding process could be smoother."},
    ],

    "schema_constrained_generation": [
        {"instruction": "Generate a valid JSON object representing a user profile. It must conform to this schema: { 'user_id': string (UUID format), 'username': string (3-20 chars, alphanumeric), 'email': string (valid email), 'age': integer (18-99), 'preferences': { 'theme': 'light' | 'dark', 'notifications': boolean } }", "input": ""},
        {"instruction": "Generate a JSON object for a restaurant menu item conforming to this schema: { 'item_id': string, 'name': string, 'description': string (max 100 chars), 'price': number (2 decimal places), 'category': 'appetizer' | 'main' | 'dessert' | 'drink', 'allergens': array of strings, 'available': boolean }", "input": ""},
        {"instruction": "Produce a JSON object representing a flight booking that matches this schema: { 'booking_id': string, 'passenger': { 'first_name': string, 'last_name': string, 'passport': string }, 'flight': { 'number': string, 'origin': string (IATA code), 'destination': string (IATA code), 'departure': string (ISO 8601 datetime), 'class': 'economy' | 'business' | 'first' } }", "input": ""},
        {"instruction": "Generate a JSON object for a software bug report following this schema exactly: { 'id': string, 'title': string, 'severity': 'low' | 'medium' | 'high' | 'critical', 'status': 'open' | 'in_progress' | 'resolved', 'steps_to_reproduce': array of strings, 'expected_behavior': string, 'actual_behavior': string, 'environment': { 'os': string, 'browser': string, 'version': string } }", "input": ""},
        {"instruction": "Create a JSON object for a weather forecast following this schema: { 'location': { 'city': string, 'country': string, 'lat': number, 'lon': number }, 'forecast': array of exactly 3 objects each with { 'date': string (YYYY-MM-DD), 'temp_high': number, 'temp_low': number, 'condition': string, 'precipitation_chance': integer (0-100) } }", "input": ""},
        {"instruction": "Generate a JSON object for a library book record following this schema: { 'isbn': string (13 digits), 'title': string, 'author': { 'first_name': string, 'last_name': string }, 'year_published': integer, 'genre': string, 'available_copies': integer (>=0), 'tags': array of strings }", "input": ""},
        {"instruction": "Produce a JSON object for a job application following this schema: { 'application_id': string, 'applicant': { 'name': string, 'email': string, 'phone': string }, 'position': string, 'department': string, 'status': 'submitted' | 'reviewing' | 'interview' | 'offer' | 'rejected', 'applied_date': string (YYYY-MM-DD), 'skills': array of strings }", "input": ""},
        {"instruction": "Generate a JSON object for a bank transaction following this schema: { 'transaction_id': string, 'account_id': string, 'type': 'debit' | 'credit', 'amount': number (positive, 2 decimal places), 'currency': string (3-letter ISO code), 'timestamp': string (ISO 8601), 'description': string, 'balance_after': number }", "input": ""},
        {"instruction": "Create a JSON object for a medical appointment following this schema: { 'appointment_id': string, 'patient': { 'id': string, 'name': string, 'dob': string (YYYY-MM-DD) }, 'doctor': { 'id': string, 'name': string, 'specialty': string }, 'datetime': string (ISO 8601), 'type': 'checkup' | 'follow_up' | 'emergency' | 'consultation', 'notes': string }", "input": ""},
        {"instruction": "Generate a JSON object for a product inventory item following this schema: { 'sku': string, 'name': string, 'category': string, 'price': number, 'cost': number, 'quantity_in_stock': integer, 'reorder_point': integer, 'supplier': { 'id': string, 'name': string }, 'last_restocked': string (YYYY-MM-DD) }", "input": ""},
        {"instruction": "Produce a JSON object for a social media post following this schema: { 'post_id': string, 'author_id': string, 'content': string (max 280 chars), 'media': array of objects with { 'type': 'image' | 'video', 'url': string }, 'hashtags': array of strings, 'created_at': string (ISO 8601), 'likes': integer (>=0), 'reposts': integer (>=0) }", "input": ""},
        {"instruction": "Generate a JSON object for a university course following this schema: { 'course_id': string, 'title': string, 'department': string, 'credits': integer (1-6), 'instructor': { 'name': string, 'email': string }, 'schedule': { 'days': array of 'Mon'|'Tue'|'Wed'|'Thu'|'Fri', 'time': string, 'room': string }, 'enrollment': { 'current': integer, 'max': integer } }", "input": ""},
        {"instruction": "Create a JSON object for a customer support ticket following this schema: { 'ticket_id': string, 'customer': { 'id': string, 'name': string, 'email': string }, 'subject': string, 'priority': 'low' | 'medium' | 'high' | 'urgent', 'status': 'open' | 'in_progress' | 'resolved' | 'closed', 'created_at': string (ISO 8601), 'tags': array of strings, 'messages': array of objects with { 'sender': string, 'content': string, 'timestamp': string } }", "input": ""},
        {"instruction": "Generate a JSON object for a real estate listing following this schema: { 'listing_id': string, 'address': { 'street': string, 'city': string, 'state': string, 'zip': string }, 'price': number, 'bedrooms': integer, 'bathrooms': number, 'sqft': integer, 'type': 'house' | 'condo' | 'apartment' | 'townhouse', 'year_built': integer, 'features': array of strings, 'listed_date': string (YYYY-MM-DD) }", "input": ""},
        {"instruction": "Produce a JSON object for a sports team roster entry following this schema: { 'player_id': string, 'name': { 'first': string, 'last': string }, 'number': integer (1-99), 'position': string, 'team': string, 'stats': { 'games_played': integer, 'points_per_game': number, 'assists_per_game': number }, 'contract': { 'years': integer, 'value_millions': number } }", "input": ""},
        {"instruction": "Generate a JSON object for an e-commerce order following this schema: { 'order_id': string, 'customer_id': string, 'items': array of objects with { 'product_id': string, 'name': string, 'quantity': integer, 'unit_price': number }, 'subtotal': number, 'tax': number, 'shipping': number, 'total': number, 'status': 'pending' | 'processing' | 'shipped' | 'delivered' | 'cancelled', 'created_at': string (ISO 8601) }", "input": ""},
        {"instruction": "Create a JSON object for a podcast episode following this schema: { 'episode_id': string, 'title': string, 'show': string, 'season': integer, 'episode_number': integer, 'duration_seconds': integer, 'published_date': string (YYYY-MM-DD), 'hosts': array of strings, 'guests': array of strings, 'topics': array of strings, 'explicit': boolean }", "input": ""},
        {"instruction": "Generate a JSON object for a gym workout log following this schema: { 'workout_id': string, 'user_id': string, 'date': string (YYYY-MM-DD), 'type': 'strength' | 'cardio' | 'flexibility' | 'hiit', 'duration_minutes': integer, 'exercises': array of objects with { 'name': string, 'sets': integer, 'reps': integer, 'weight_kg': number or null }, 'calories_burned': integer, 'notes': string }", "input": ""},
        {"instruction": "Produce a JSON object for a news article metadata entry following this schema: { 'article_id': string, 'headline': string, 'summary': string (max 200 chars), 'author': string, 'publication': string, 'published_at': string (ISO 8601), 'category': string, 'tags': array of strings, 'url': string, 'word_count': integer, 'read_time_minutes': integer }", "input": ""},
        {"instruction": "Generate a JSON object for a cloud infrastructure resource following this schema: { 'resource_id': string, 'name': string, 'type': 'vm' | 'database' | 'storage' | 'network' | 'container', 'provider': 'aws' | 'azure' | 'gcp', 'region': string, 'status': 'running' | 'stopped' | 'terminated', 'created_at': string (ISO 8601), 'tags': object with string keys and string values, 'monthly_cost_usd': number }", "input": ""},
    ],

    "classification": [
        {"instruction": "Classify the sentiment of the following text. Return a JSON object with keys: 'label' (must be exactly one of: 'positive', 'negative', 'neutral'), 'confidence' (float 0.0-1.0), 'reasoning' (string).", "input": "The customer service was slow and the product arrived damaged. I'm very disappointed."},
        {"instruction": "Classify the following email as spam or not spam. Return a JSON object with keys: 'label' (exactly 'spam' or 'not_spam'), 'confidence' (float 0.0-1.0), 'key_indicators' (list of strings explaining why).", "input": "Congratulations! You have been selected as a winner of our $1,000,000 lottery. Click here to claim your prize immediately. Limited time offer!"},
        {"instruction": "Classify the topic of the following news headline. The label must be exactly one of: 'politics', 'technology', 'sports', 'health', 'business', 'entertainment', 'science'. Return JSON with keys: 'label', 'confidence' (float), 'secondary_label' (optional, same set or null).", "input": "NASA's James Webb Telescope Captures Unprecedented Images of Distant Galaxy Formation"},
        {"instruction": "Classify the intent of the following customer support message. Label must be exactly one of: 'refund_request', 'technical_issue', 'account_access', 'shipping_inquiry', 'product_question', 'complaint', 'compliment'. Return JSON: { 'label': string, 'confidence': float, 'urgency': 'low' | 'medium' | 'high' }.", "input": "Hi, I placed an order 3 weeks ago and it still hasn't arrived. I've checked the tracking and it's been stuck at the distribution center for 10 days. I need this for an event next week."},
        {"instruction": "Classify the programming language of the following code snippet. Label must be exactly one of: 'python', 'javascript', 'java', 'cpp', 'rust', 'go', 'unknown'. Return JSON: { 'label': string, 'confidence': float, 'clues': list of strings }.", "input": "fn main() {\n    let mut v: Vec<i32> = vec![1, 2, 3];\n    v.push(4);\n    println!(\"{:?}\", v);\n}"},
        {"instruction": "Classify the toxicity level of the following online comment. Label must be exactly one of: 'safe', 'mild', 'moderate', 'severe'. Return JSON: { 'label': string, 'confidence': float, 'explanation': string }.", "input": "This is the worst article I've ever read. The author clearly has no idea what they're talking about and should just stop writing."},
        {"instruction": "Classify the emotion expressed in the following text. Label must be exactly one of: 'joy', 'sadness', 'anger', 'fear', 'surprise', 'disgust', 'neutral'. Return JSON: { 'label': string, 'confidence': float, 'intensity': 'low' | 'medium' | 'high' }.", "input": "I just found out I got into my dream graduate program! I've been working toward this for years and I honestly can't believe it happened."},
        {"instruction": "Classify the difficulty level of the following programming problem. Label must be exactly one of: 'easy', 'medium', 'hard', 'expert'. Return JSON: { 'label': string, 'confidence': float, 'reasoning': string }.", "input": "Given an unsorted array of integers, find the length of the longest increasing subsequence."},
        {"instruction": "Classify the language of the following text. Label must be an ISO 639-1 two-letter code (e.g., 'en', 'es', 'fr', 'de', 'zh', 'ja', 'ar', 'pt'). Return JSON: { 'label': string, 'confidence': float, 'language_name': string }.", "input": "El aprendizaje automático es una rama de la inteligencia artificial que permite a los sistemas aprender de los datos."},
        {"instruction": "Classify the medical urgency of the following symptom description. Label must be exactly one of: 'non_urgent', 'see_doctor_soon', 'urgent_care', 'emergency'. Return JSON: { 'label': string, 'confidence': float, 'reasoning': string }.", "input": "Patient reports sudden severe headache described as the worst of their life, onset 20 minutes ago, accompanied by neck stiffness and sensitivity to light."},
        {"instruction": "Classify whether the following text contains personally identifiable information (PII). Label must be exactly 'contains_pii' or 'no_pii'. Return JSON: { 'label': string, 'confidence': float, 'pii_types': list of strings (empty if no PII) }.", "input": "Please contact John Smith at john.smith@email.com or call (555) 867-5309. His SSN on file is 123-45-6789."},
        {"instruction": "Classify the genre of the following book excerpt. Label must be exactly one of: 'fiction', 'non_fiction', 'science_fiction', 'fantasy', 'mystery', 'romance', 'thriller', 'biography'. Return JSON: { 'label': string, 'confidence': float }.", "input": "The twin suns of Kerath set slowly over the crystalline mountains, casting long purple shadows across the barren plains where Commander Zara Vex had crash-landed her interceptor three days ago."},
        {"instruction": "Classify the severity of the following software bug report. Label must be exactly one of: 'cosmetic', 'minor', 'major', 'critical', 'blocker'. Return JSON: { 'label': string, 'confidence': float, 'impact': string }.", "input": "Application crashes immediately when user attempts to process a payment. All users are affected and no workaround exists. Revenue is being impacted."},
        {"instruction": "Classify the formality level of the following text. Label must be exactly one of: 'very_informal', 'informal', 'neutral', 'formal', 'very_formal'. Return JSON: { 'label': string, 'confidence': float }.", "input": "Dear Mr. Henderson, I am writing to formally express my interest in the Senior Research Analyst position advertised on your organization's website. Please find enclosed my curriculum vitae for your consideration."},
        {"instruction": "Classify whether the following claim is factually accurate. Label must be exactly one of: 'true', 'false', 'partially_true', 'unverifiable'. Return JSON: { 'label': string, 'confidence': float, 'explanation': string }.", "input": "The Great Wall of China is visible from space with the naked eye."},
        {"instruction": "Classify the age group this piece of content is appropriate for. Label must be exactly one of: 'all_ages', 'children', 'teens', 'adults_only'. Return JSON: { 'label': string, 'confidence': float, 'reasoning': string }.", "input": "A lighthearted animated story about a young bunny who learns the importance of sharing with friends through a series of colorful adventures in the forest."},
        {"instruction": "Classify the type of logical fallacy (if any) present in the following argument. Label must be exactly one of: 'ad_hominem', 'straw_man', 'false_dichotomy', 'slippery_slope', 'appeal_to_authority', 'no_fallacy'. Return JSON: { 'label': string, 'confidence': float, 'explanation': string }.", "input": "We shouldn't listen to his climate change arguments. He drives a gas-powered car, so he clearly doesn't care about the environment."},
        {"instruction": "Classify the type of the following database query. Label must be exactly one of: 'select', 'insert', 'update', 'delete', 'create', 'drop', 'alter'. Return JSON: { 'label': string, 'confidence': float }.", "input": "UPDATE employees SET salary = salary * 1.05 WHERE department = 'Engineering' AND performance_rating >= 4;"},
        {"instruction": "Classify the risk level of the following financial investment description. Label must be exactly one of: 'very_low', 'low', 'moderate', 'high', 'very_high'. Return JSON: { 'label': string, 'confidence': float, 'factors': list of strings }.", "input": "A leveraged ETF that provides 3x daily returns on a basket of small-cap biotech stocks, with daily rebalancing."},
        {"instruction": "Classify the type of the following customer feedback. Label must be exactly one of: 'feature_request', 'bug_report', 'praise', 'general_inquiry', 'billing_issue', 'cancellation'. Return JSON: { 'label': string, 'confidence': float, 'priority': 'low' | 'medium' | 'high' }.", "input": "I love the app but it would be amazing if you could add the ability to export data as a CSV file. That's the one thing holding me back from upgrading to premium."},
    ],

    "json_repair": [
        {"instruction": "The following JSON is malformed. Fix all errors and return valid, properly formatted JSON. Do not change the intended data — only fix syntax errors.", "input": "{\"name\": \"Alice\", \"age\": 30, \"hobbies\": [\"reading\" \"cooking\", \"hiking\"], \"address\": {\"city\": \"Denver\", \"state\": \"CO\"}"},
        {"instruction": "Fix the malformed JSON below and return valid JSON. Common issues include missing commas, unquoted keys, trailing commas, and mismatched brackets.", "input": "{name: 'Bob', scores: [95, 87, 92,], meta: {active: true, role: \"admin\"}}"},
        {"instruction": "The following JSON has multiple errors. Repair it and return valid JSON.", "input": "{\"products\": [{\"id\": 1, \"title\": \"Widget\", \"price\": 9.99}, {\"id\": 2 \"title\": \"Gadget\" \"price\": 14.99}], \"total\": 24.98,}"},
        {"instruction": "This JSON was truncated during transmission. Complete and repair it so it is valid JSON, inferring the most reasonable completion based on the existing structure.", "input": "{\"order\": {\"id\": \"ORD-4521\", \"items\": [{\"sku\": \"A1\", \"qty\": 2}, {\"sku\": \"B3\", \"qty\":"},
        {"instruction": "Fix the following JSON. It contains Python-style single quotes and boolean values that are not valid JSON. Convert to valid JSON format.", "input": "{'user': 'carol', 'active': True, 'score': 88.5, 'tags': ['admin', 'beta'], 'deleted': False}"},
        {"instruction": "The following JSON has incorrect nesting and mismatched brackets. Repair it and return valid JSON.", "input": "{\"config\": {\"debug\": true, \"timeout\": 30}, \"servers\": [\"web01\", \"web02\"], \"ports\": [80, 443}"},
        {"instruction": "This JSON contains duplicate keys and invalid values. Remove duplicate keys (keep the last occurrence) and fix any invalid values. Return valid JSON.", "input": "{\"status\": \"active\", \"count\": 5, \"count\": 10, \"enabled\": yes, \"ratio\": .75}"},
        {"instruction": "The following JSON uses JavaScript-style comments which are not valid in JSON. Remove all comments and return valid JSON.", "input": "{\n  // User configuration\n  \"username\": \"admin\",\n  \"timeout\": 60, // seconds\n  \"retry\": true /* enable retries */\n}"},
        {"instruction": "Fix the following JSON which has a number formatted as a string and a date formatted incorrectly. Return corrected valid JSON.", "input": "{\"product_id\": \"12345\", \"price\": \"29.99\", \"created_date\": \"04/15/2024\", \"in_stock\": \"true\"}"},
        {"instruction": "The following JSON array has inconsistent formatting and a missing closing bracket. Repair it and return valid, properly formatted JSON.", "input": "[{\"id\": 1, \"name\": \"Alice\"}, {\"id\": 2, \"name\": \"Bob\", {\"id\": 3, \"name\": \"Charlie\"}]"},
        {"instruction": "Fix the following deeply nested JSON that has multiple syntax errors. Return valid JSON.", "input": "{\"level1\": {\"level2\": {\"level3\": {\"value\": 42, \"list\": [1, 2, 3,]}, \"flag\": True}, \"name\": 'nested'}}"},
        {"instruction": "The following JSON has control characters and unescaped special characters in string values. Fix all issues and return valid JSON.", "input": "{\"message\": \"Hello\nWorld\", \"path\": \"C:\\Users\\admin\", \"quote\": \"He said \\\"hello\\\"\"}"},
        {"instruction": "This JSON was serialized incorrectly and has None and undefined values from Python/JavaScript. Replace all None/null/undefined with JSON null. Return valid JSON.", "input": "{\"user\": \"Alice\", \"middle_name\": None, \"nickname\": undefined, \"score\": null, \"data\": [1, None, 3]}"},
        {"instruction": "The following JSON has numeric keys which are invalid in JSON objects. Convert them to string keys and return valid JSON.", "input": "{1: \"first\", 2: \"second\", 3: \"third\", 4: \"fourth\"}"},
        {"instruction": "Fix the following JSON that has a trailing comma after the last element in both an object and an array. Return valid JSON.", "input": "{\"items\": [\"apple\", \"banana\", \"cherry\",], \"count\": 3, \"active\": true,}"},
        {"instruction": "The following JSON has mixed array types that caused parsing errors and some values are NaN or Infinity which are not valid JSON. Fix all issues.", "input": "{\"values\": [1, 2, NaN, 4, Infinity], \"ratio\": NaN, \"max\": Infinity}"},
        {"instruction": "Fix the following JSON which has a BOM (byte order mark) at the start and some unicode escape issues. Return clean valid JSON.", "input": "\ufeff{\"name\": \"caf\\u00e9\", \"city\": \"M\\u00fcnich\", \"symbol\": \"\\u20ac50\"}"},
        {"instruction": "The following JSON object has properties separated by semicolons instead of commas. Fix it and return valid JSON.", "input": "{\"first_name\": \"John\"; \"last_name\": \"Doe\"; \"age\": 30; \"city\": \"Austin\"}"},
        {"instruction": "This JSON has an extra closing brace and a missing colon. Fix all syntax errors and return valid JSON.", "input": "{\"name\": \"test\", \"version\" \"1.0\", \"active\": true}}"},
        {"instruction": "The following JSON uses equals signs instead of colons for key-value pairs. Fix it and return valid JSON.", "input": "{\"host\" = \"localhost\", \"port\" = 5432, \"database\" = \"mydb\", \"ssl\" = true}"},
    ],

    "tool_call": [
        {"instruction": "Generate a JSON object representing a function call to `search_web` with the following signature: search_web(query: str, num_results: int = 5, safe_search: bool = True). The call should search for recent Python tutorials for beginners.", "input": ""},
        {"instruction": "Generate a JSON object representing a function call to `send_email` with signature: send_email(to: list[str], subject: str, body: str, cc: list[str] = [], priority: 'low' | 'normal' | 'high' = 'normal'). Send a meeting reminder to alice@example.com and bob@example.com.", "input": ""},
        {"instruction": "Produce a JSON tool call object for `get_weather` with signature: get_weather(city: str, country_code: str, units: 'metric' | 'imperial' = 'metric', days: int = 1). Fetch a 5-day forecast for London, UK in metric units.", "input": ""},
        {"instruction": "Generate a JSON object for a call to `create_calendar_event` with signature: create_calendar_event(title: str, start_datetime: str, end_datetime: str, attendees: list[str], location: str = '', description: str = '', recurring: bool = False). Schedule a 1-hour team standup every day this week.", "input": ""},
        {"instruction": "Produce a JSON tool call for `database_query` with signature: database_query(table: str, filters: dict, fields: list[str], limit: int = 100, order_by: str = 'id', ascending: bool = True). Query the 'orders' table for all orders over $500 from the past 30 days, returning only id, customer_id, and total.", "input": ""},
        {"instruction": "Generate a JSON tool call for `translate_text` with signature: translate_text(text: str, source_lang: str, target_lang: str, formality: 'informal' | 'formal' = 'informal'). Translate a formal business letter from English to Spanish.", "input": "Dear Mr. Rodriguez, I am writing to confirm our meeting scheduled for next Tuesday at 2:00 PM."},
        {"instruction": "Produce a JSON object for a call to `resize_image` with signature: resize_image(image_path: str, width: int, height: int, maintain_aspect_ratio: bool = True, output_format: 'jpg' | 'png' | 'webp' = 'jpg', quality: int = 85). Resize a profile photo to 400x400 pixels as a high-quality PNG.", "input": ""},
        {"instruction": "Generate a JSON tool call for `run_sql_query` with signature: run_sql_query(query: str, database: str, timeout_seconds: int = 30, read_only: bool = True). Run a query to find the top 10 customers by total purchase amount in the 'sales_db' database.", "input": ""},
        {"instruction": "Produce a JSON object for a call to `send_sms` with signature: send_sms(to: str, message: str, sender_id: str = 'NOTIFY', schedule_time: str | None = None). Send a delivery notification SMS to +15125550192.", "input": ""},
        {"instruction": "Generate a JSON tool call for `create_github_issue` with signature: create_github_issue(repo: str, title: str, body: str, labels: list[str] = [], assignees: list[str] = [], milestone: int | None = None). Create a bug report issue in the 'myorg/backend-api' repository.", "input": ""},
        {"instruction": "Produce a JSON object for a call to `calculate_route` with signature: calculate_route(origin: str, destination: str, waypoints: list[str] = [], mode: 'driving' | 'walking' | 'cycling' | 'transit' = 'driving', avoid_tolls: bool = False, departure_time: str | None = None). Get driving directions from Austin to Houston avoiding tolls.", "input": ""},
        {"instruction": "Generate a JSON tool call for `generate_report` with signature: generate_report(report_type: str, start_date: str, end_date: str, filters: dict = {}, format: 'pdf' | 'csv' | 'excel' = 'pdf', recipients: list[str] = []). Generate a monthly sales report for March 2024 in Excel format.", "input": ""},
        {"instruction": "Produce a JSON object for a call to `set_reminder` with signature: set_reminder(title: str, datetime: str, message: str, repeat: 'none' | 'daily' | 'weekly' | 'monthly' = 'none', notify_via: list['email' | 'sms' | 'push'] = ['push']). Set a weekly medication reminder every Monday at 8am.", "input": ""},
        {"instruction": "Generate a JSON tool call for `upload_file` with signature: upload_file(file_path: str, destination: str, bucket: str, make_public: bool = False, metadata: dict = {}, content_type: str | None = None). Upload a PDF report to the 'reports' bucket in the 'documents/2024/q1' folder.", "input": ""},
        {"instruction": "Produce a JSON object for a call to `analyze_sentiment` with signature: analyze_sentiment(text: str, language: str = 'en', granularity: 'document' | 'sentence' | 'aspect' = 'document', aspects: list[str] = []). Analyze customer reviews at the aspect level for 'price', 'quality', and 'service'.", "input": "The product quality is excellent but the price is way too high. Customer service was helpful though."},
        {"instruction": "Generate a JSON tool call for `book_flight` with signature: book_flight(origin: str, destination: str, departure_date: str, return_date: str | None = None, passengers: int = 1, cabin_class: 'economy' | 'business' | 'first' = 'economy', max_price: float | None = None). Book a round-trip business class flight from SFO to LHR.", "input": ""},
        {"instruction": "Produce a JSON object for a call to `execute_code` with signature: execute_code(code: str, language: 'python' | 'javascript' | 'bash', timeout_seconds: int = 10, environment_vars: dict = {}, capture_output: bool = True). Run a Python script that calculates the first 10 Fibonacci numbers.", "input": ""},
        {"instruction": "Generate a JSON tool call for `create_invoice` with signature: create_invoice(client_name: str, client_email: str, items: list[dict], due_date: str, currency: str = 'USD', notes: str = '', tax_rate: float = 0.0). Create an invoice for a web development project with 3 line items.", "input": ""},
        {"instruction": "Produce a JSON object for a call to `moderate_content` with signature: moderate_content(content: str, content_type: 'text' | 'image_url', categories: list[str] = ['hate', 'violence', 'sexual', 'spam'], threshold: float = 0.7, language: str = 'en'). Check a user-submitted comment for hate speech and spam.", "input": "This is a test comment that needs to be checked for policy violations before being posted publicly."},
        {"instruction": "Generate a JSON tool call for `sync_contacts` with signature: sync_contacts(source: 'google' | 'outlook' | 'apple', destination: 'crm' | 'database', filters: dict = {}, overwrite_existing: bool = False, dry_run: bool = True, fields: list[str] = ['name', 'email', 'phone']). Do a dry-run sync of all Google contacts to the CRM, importing only name, email, phone, and company.", "input": ""},
    ],
}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_prompt_template(name: str) -> str:
    prompts_dir = Path(__file__).parent.parent / "prompts"
    return (prompts_dir / name).read_text().strip()


def extract_json_from_response(text: str) -> str | None:
    text = text.strip()
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    for start_char in ['{', '[']:
        start = text.find(start_char)
        if start == -1:
            continue
        for end in range(len(text), start, -1):
            candidate = text[start:end]
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                continue
    return None


def call_teacher(client, model, instruction, input_text, max_tokens, temperature):
    system_prompt = load_prompt_template("teacher_system.txt")
    user_template = load_prompt_template("teacher_user.txt")
    input_block = f"Input:\n{input_text}" if input_text.strip() else ""
    user_content = user_template.replace("{instruction}", instruction).replace("{input}", input_block)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max_retries", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    gen_cfg = cfg["teacher_generation"]
    api_cfg = cfg["utsa_api"]
    model_id = cfg["teacher_model"]

    # APPEND to existing dataset file
    output_path = Path(gen_cfg["output_file"])
    output_path.parent.mkdir(exist_ok=True)

    existing_count = 0
    if output_path.exists():
        with open(output_path) as f:
            existing_count = sum(1 for line in f if line.strip())

    print(f"Existing examples : {existing_count}")
    print(f"Teacher model     : {model_id}")
    print(f"Prompts this run  : {sum(len(v) for v in TASK_PROMPTS.values())}")

    client = OpenAI(
        api_key=api_cfg["api_key"],
        base_url=api_cfg["base_url"],
    )

    total_generated = 0
    total_discarded = 0

    with open(output_path, "a") as out_f:
        for task_type, prompts in TASK_PROMPTS.items():
            print(f"\n── Task type: {task_type} ({len(prompts)} prompts) ──")

            for prompt_data in tqdm(prompts, desc=task_type):
                instruction = prompt_data["instruction"]
                input_text = prompt_data.get("input", "")

                success = False
                for attempt in range(args.max_retries):
                    try:
                        response_text = call_teacher(
                            client=client,
                            model=model_id,
                            instruction=instruction,
                            input_text=input_text,
                            max_tokens=gen_cfg["max_new_tokens"],
                            temperature=gen_cfg["temperature"],
                        )
                        valid_json = extract_json_from_response(response_text)
                        if valid_json is not None:
                            record = {
                                "instruction": instruction,
                                "input": input_text,
                                "output": valid_json,
                                "task_type": task_type,
                            }
                            out_f.write(json.dumps(record) + "\n")
                            out_f.flush()
                            total_generated += 1
                            success = True
                            break
                        else:
                            print(f"  Attempt {attempt + 1}: Invalid JSON, retrying...")
                    except Exception as e:
                        print(f"  Attempt {attempt + 1}: API error — {e}")
                        time.sleep(2)

                if not success:
                    print(f"  DISCARDED after {args.max_retries} attempts.")
                    total_discarded += 1

    print(f"\n=== Run complete ===")
    print(f"  Generated this run : {total_generated}")
    print(f"  Discarded this run : {total_discarded}")
    print(f"  Total in dataset   : {existing_count + total_generated}")
    print(f"\nRun again to add more, or run split_dataset.py when done.")


if __name__ == "__main__":
    main()
