# ---------------------------------------------------------------------------
# entity and relation types; GLiNER-RE receives the descriptions, OSITWATCH-TG only the names
# ---------------------------------------------------------------------------

ENTITY_TYPES = [
    "Tool: autonomous software/script (stealers, bots, exploit kits, checkers, crypters, SMS panels).",
    "Service: human-operated offered or requested service; hacking-for-hire, document editing, etc.",
    "Data: records/credentials traded; logs, dumps, cookies, bank statements, fullz, carding data. Identity documents are always Data.",
    "Asset: ready-to-use operational item you can log into or deploy — accounts, servers, devices, panels.",
    "Feature: any advertised property/capability of a Tool/Service/Data/Asset. Bypass capabilities are Features.",
    "TargetedService: a named platform/brand that is the explicit victim of an attack.",
    "DigitalInfrastructure: attack-supporting infrastructure (botnets, bulletproof hosting, proxies/VPNs, SMTP relays).",
    "Campaign: coordinated attack/abuse campaign.",
    "Location: named country, city, or region. NEVER label OS names as Location.",
    "Vulnerability: software/config weakness (CVE, misconfiguration).",
    "Quantity: count, range, or approximate amount. Not prices.",
    "Price: a specific price or pricing tier. Always a separate row.",
    "Contact: the message author — use the first @handle found, or 'author:ID' if no handle.",
]

RELATION_TYPES = [
    "offers: poster or actor is selling or providing this cybersecurity item",
    "requests: poster or actor is looking to buy or acquire this item",
    "targets: tool or service attacks, exploits, or compromises this system or platform",
    "has: entity possesses, includes, or features this property or sub-entity",
]

# ---------------------------------------------------------------------------
# (head_type, tail_type) pairs that never occur as a relation
# ---------------------------------------------------------------------------

NEVER_OBSERVED_PAIR_TYPES = {
    ("Asset", "Contact"), ("Campaign", "Campaign"), ("Campaign", "Contact"),
    ("Data", "Contact"), ("DigitalInfrastructure", "Contact"),
    ("Feature", "Campaign"), ("Feature", "Contact"),
    ("Location", "Campaign"), ("Location", "Contact"), ("Location", "Vulnerability"),
    ("Price", "Campaign"), ("Price", "Contact"), ("Price", "Data"),
    ("Price", "DigitalInfrastructure"), ("Price", "Service"), ("Price", "Vulnerability"),
    ("Quantity", "Campaign"), ("Quantity", "Contact"), ("Quantity", "Service"),
    ("Quantity", "Tool"), ("Quantity", "Vulnerability"),
    ("TargetedService", "Campaign"), ("TargetedService", "Contact"), ("TargetedService", "Vulnerability"),
    ("Tool", "Contact"),
    ("Vulnerability", "Asset"), ("Vulnerability", "Campaign"),
    ("Vulnerability", "Contact"), ("Vulnerability", "Quantity"),
}