"""
Rule-based skill extractor for FreelanceMatch (Phase 7).

HOW IT WORKS (simple version)
-----------------------------
1. SKILL_DICTIONARY below lists skills we know about. Each skill has a
   "canonical" display name (e.g. "Node.js") and a list of aliases that
   people actually write in job posts (e.g. "node.js", "nodejs", "node js").
2. We compile all aliases into ONE regular expression and scan the text.
3. A skill is only returned if one of its aliases really appears in the text.
   Nothing is guessed or inferred - no mention in the text, no skill.

WHY A DICTIONARY (and not ML)?
------------------------------
It is transparent, fast, easy to explain in a viva, and easy to extend: to
support a new skill you only add one line to SKILL_DICTIONARY.

KNOWN LIMITATIONS (be honest about these in your report)
--------------------------------------------------------
* Only skills that are in the dictionary can be found.
* Some words are ambiguous in plain English ("excel", "go", "swift", "rust",
  "react"). For those we only accept safer phrases (e.g. "microsoft excel",
  "golang", "swift programming") or add a guard rule - see ALIAS_PATTERNS.
  A few false positives / misses are still possible.
* The input text is expected to be ALREADY cleaned and lower-cased
  (see ml/preprocessing.clean_text).
"""

import re

# ---------------------------------------------------------------------------
# 1. THE SKILL DICTIONARY  (edit this to add / remove skills)
#    Format:  "Canonical Name": ["alias 1", "alias 2", ...]   (aliases lowercase)
# ---------------------------------------------------------------------------
SKILL_DICTIONARY = {
    # --- Programming languages -------------------------------------------
    "Python": ["python", "python3", "python 3"],
    "JavaScript": ["javascript", "java script", "ecmascript", "es6", "vanilla js"],
    "TypeScript": ["typescript"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "c sharp", "csharp"],
    "C": ["c programming", "c language"],
    "Go": ["golang", "go language", "go programming"],
    "Rust": ["rust programming", "rust language", "rust developer", "rust lang"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "Ruby on Rails": ["ruby on rails", "rails"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift programming", "swift language", "swiftui", "swift developer"],
    "Objective-C": ["objective-c", "objective c"],
    "Dart": ["dart"],
    "Scala": ["scala"],
    "R": ["r programming", "r language", "rstudio", "r studio"],
    "MATLAB": ["matlab"],
    "Perl": ["perl"],
    "Bash/Shell": ["bash scripting", "bash script", "shell scripting", "shell script"],
    "PowerShell": ["powershell"],
    "SQL": ["sql"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "VBA": ["vba"],
    "Solidity": ["solidity"],
    "Lua": ["lua"],
    "Elixir": ["elixir"],

    # --- Web frameworks & libraries --------------------------------------
    "React": ["react", "reactjs", "react.js", "react js"],
    "Next.js": ["next.js", "nextjs", "next js"],
    "Vue.js": ["vue", "vue.js", "vuejs", "vue js"],
    "Angular": ["angular", "angularjs", "angular.js"],
    "Svelte": ["svelte", "sveltekit"],
    "jQuery": ["jquery"],
    "Redux": ["redux"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Express.js": ["express.js", "expressjs", "express js"],
    "NestJS": ["nestjs", "nest.js"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring boot", "springboot", "spring framework"],
    "Laravel": ["laravel"],
    "CodeIgniter": ["codeigniter"],
    "Symfony": ["symfony"],
    ".NET": [".net", "dotnet", ".net core", "dotnet core"],
    "ASP.NET": ["asp.net", "asp net"],
    "Bootstrap": ["bootstrap"],
    "Tailwind CSS": ["tailwind", "tailwindcss", "tailwind css"],
    "GraphQL": ["graphql"],
    "REST API": ["rest api", "rest apis", "restful api", "restful apis", "restful"],
    "API Integration": ["api integration", "api integrations", "api development"],
    "Microservices": ["microservices", "microservice"],

    # --- Mobile -----------------------------------------------------------
    "Android": ["android"],
    "iOS": ["ios"],
    "Flutter": ["flutter"],
    "React Native": ["react native"],

    # --- Databases --------------------------------------------------------
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo db", "mongo"],
    "SQLite": ["sqlite"],
    "Redis": ["redis"],
    "Firebase": ["firebase"],
    "Microsoft SQL Server": ["sql server", "mssql", "ms sql"],
    "Oracle": ["oracle database", "oracle db", "pl/sql"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    "Cassandra": ["cassandra"],
    "DynamoDB": ["dynamodb"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "big query"],

    # --- Cloud, DevOps & tools -------------------------------------------
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Google Cloud": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Jenkins": ["jenkins"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    "Git": ["git"],
    "GitHub": ["github"],
    "GitLab": ["gitlab"],
    "Linux": ["linux"],
    "Nginx": ["nginx"],
    "Ansible": ["ansible"],
    "DevOps": ["devops"],
    "Jira": ["jira"],
    "Agile/Scrum": ["scrum", "agile methodology", "agile methodologies", "agile development",
                    "agile environment", "agile scrum", "agile/scrum", "agile workflow"],

    # --- Data science, ML & AI -------------------------------------------
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Artificial Intelligence": ["artificial intelligence", "ai"],
    "Generative AI": ["generative ai", "gen ai"],
    "LLM": ["llm", "llms", "large language model", "large language models"],
    "ChatGPT/OpenAI": ["chatgpt", "openai", "gpt-4", "gpt4"],
    "LangChain": ["langchain"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Keras": ["keras"],
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Data Science": ["data science"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Data Visualization": ["data visualization", "data visualisation"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Microsoft Excel": ["microsoft excel", "ms excel", "excel spreadsheet",
                        "excel spreadsheets", "advanced excel", "google sheets"],
    "Web Scraping": ["web scraping", "web scraper", "web scrapers", "data scraping",
                     "scrapy", "beautifulsoup", "beautiful soup"],
    "ETL": ["etl"],
    "Apache Spark": ["apache spark", "pyspark"],
    "Hadoop": ["hadoop"],

    # --- Testing & security ----------------------------------------------
    "Selenium": ["selenium"],
    "Cypress": ["cypress"],
    "Unit Testing": ["unit testing", "unit tests"],
    "Cybersecurity": ["cybersecurity", "cyber security", "penetration testing", "pentest"],

    # --- CMS, e-commerce & no-code ---------------------------------------
    "WordPress": ["wordpress"],
    "Shopify": ["shopify"],
    "WooCommerce": ["woocommerce", "woo commerce"],
    "Wix": ["wix"],
    "Squarespace": ["squarespace"],
    "Webflow": ["webflow"],
    "Magento": ["magento"],
    "Salesforce": ["salesforce"],
    "Zapier": ["zapier"],
    "Airtable": ["airtable"],
    "HubSpot": ["hubspot"],

    # --- Design & creative -----------------------------------------------
    "Figma": ["figma"],
    "Adobe Photoshop": ["photoshop", "adobe photoshop"],
    "Adobe Illustrator": ["illustrator", "adobe illustrator"],
    "Adobe XD": ["adobe xd"],
    "Canva": ["canva"],
    "UI/UX Design": ["ui/ux", "ui ux", "ux/ui", "ux design", "ui design",
                     "user experience", "user interface design"],

    # --- Games, 3D, blockchain -------------------------------------------
    "Unity": ["unity3d", "unity game", "unity developer", "unity engine"],
    "Unreal Engine": ["unreal engine"],
    "Blender": ["blender 3d", "blender"],
    "Blockchain": ["blockchain", "smart contract", "smart contracts", "web3"],

    # --- Digital marketing tools -----------------------------------------
    "SEO": ["seo", "search engine optimization"],
    "Google Analytics": ["google analytics"],
    "Google Ads": ["google ads", "adwords", "google adwords"],
    "Facebook Ads": ["facebook ads", "meta ads", "facebook advertising"],
}

# ---------------------------------------------------------------------------
# 2. GUARD RULES for words that are also normal English.
#    alias -> raw regex used INSTEAD of the plain (escaped) alias.
# ---------------------------------------------------------------------------
ALIAS_PATTERNS = {
    # "react" the library vs "react to feedback" the verb
    "react": r"react(?!\s+(?:to|quickly|fast|promptly|positively|accordingly|"
             r"appropriately|rapidly|well|when|if)\b)",
    # "ml" the abbreviation vs millilitres ("150 ml", "75ml")
    "ml": r"(?<!\d)(?<!\d\s)ml",
}

# Characters that, if directly touching a match, mean we are INSIDE a longer
# word (e.g. "java" inside "javascript", "sql" inside "mysql", "c" in "css").
_LEFT_GUARD = r"(?<![a-z0-9_+#.])"
_RIGHT_GUARD = r"(?![a-z0-9_+#])"


def _alias_pattern(alias):
    """Turn an alias into a regex fragment (spaces match any whitespace)."""
    if alias in ALIAS_PATTERNS:
        return ALIAS_PATTERNS[alias]
    return r"\s+".join(re.escape(part) for part in alias.split(" "))


class SkillExtractor:
    """Find dictionary skills in already-cleaned, lower-case text."""

    def __init__(self, dictionary=None):
        self.dictionary = dictionary or SKILL_DICTIONARY
        self._alias_to_skill = {}
        for skill, aliases in self.dictionary.items():
            for alias in aliases:
                key = alias.lower()
                if key in self._alias_to_skill and self._alias_to_skill[key] != skill:
                    raise ValueError(
                        f"Alias '{key}' is assigned to both "
                        f"'{self._alias_to_skill[key]}' and '{skill}'"
                    )
                self._alias_to_skill[key] = skill

        # Longest aliases first so "react native" wins over "react",
        # and "ruby on rails" wins over "ruby".
        ordered = sorted(self._alias_to_skill, key=len, reverse=True)
        alternation = "|".join(_alias_pattern(a) for a in ordered)
        self._regex = re.compile(f"{_LEFT_GUARD}({alternation}){_RIGHT_GUARD}")

    def extract(self, text):
        """Return a sorted list of unique canonical skill names found in text."""
        if not text:
            return []
        found = set()
        for match in self._regex.finditer(text):
            key = re.sub(r"\s+", " ", match.group(1))
            skill = self._alias_to_skill.get(key)
            if skill:
                found.add(skill)
        return sorted(found)

    @property
    def skill_names(self):
        return sorted(self.dictionary)


# One shared instance - building the regex once keeps preprocessing fast.
_DEFAULT_EXTRACTOR = SkillExtractor()


def extract_skills(text):
    """Convenience wrapper using the default dictionary."""
    return _DEFAULT_EXTRACTOR.extract(text)
