"""The demo tenant's content taxonomy: 12 knowledge areas.

Each area is defined by (a) an arXiv query used to pull real research
abstracts, (b) the arXiv categories that map to it -- used as *ground
truth* for topic/multi-topic evaluation (a paper cross-listed in two areas'
categories is genuinely a two-topic document), and (c) a curated list of
Wikipedia article titles for long-form, sectioned content.

The taxonomy is used ONLY for building the corpus and for evaluation. The
system itself never sees these labels: topics are discovered from the text.
"""
from __future__ import annotations

AREAS: dict[str, dict] = {
    "nlp": {
        "label": "Natural Language Processing",
        "arxiv_query": "cat:cs.CL",
        "arxiv_cats": ["cs.CL"],
        "wiki": ["Natural language processing", "Machine translation", "Word embedding",
                 "Transformer (deep learning architecture)", "Large language model", "Sentiment analysis",
                 "Named-entity recognition", "Speech recognition", "Information retrieval",
                 "Question answering", "Topic model", "BERT (language model)", "Tf–idf", "Text mining"],
    },
    "cv": {
        "label": "Computer Vision",
        "arxiv_query": "cat:cs.CV",
        "arxiv_cats": ["cs.CV", "eess.IV"],
        "wiki": ["Computer vision", "Convolutional neural network", "Object detection", "Image segmentation",
                 "Facial recognition system", "Optical character recognition", "Generative adversarial network",
                 "Optical flow", "Structure from motion", "Medical imaging", "Self-driving car",
                 "Digital image processing", "Edge detection", "Image-based modeling and rendering"],
    },
    "ml": {
        "label": "Machine Learning",
        "arxiv_query": "cat:cs.LG ANDNOT cat:cs.CV ANDNOT cat:cs.CL ANDNOT cat:cs.RO",
        "arxiv_cats": ["cs.LG", "stat.ML", "cs.AI"],
        "wiki": ["Machine learning", "Deep learning", "Reinforcement learning", "Support vector machine",
                 "Random forest", "Gradient descent", "Overfitting", "Bayesian network", "Backpropagation",
                 "Federated learning", "Transfer learning", "Unsupervised learning", "Dimensionality reduction",
                 "Recommender system"],
    },
    "robotics": {
        "label": "Robotics & Control",
        "arxiv_query": "cat:cs.RO",
        "arxiv_cats": ["cs.RO", "eess.SY", "cs.SY"],
        "wiki": ["Robotics", "Simultaneous localization and mapping", "Motion planning", "Control theory",
                 "PID controller", "Kalman filter", "Unmanned aerial vehicle", "Industrial robot",
                 "Humanoid robot", "Swarm robotics", "Robot kinematics", "Model predictive control",
                 "Haptic technology", "Mobile robot"],
    },
    "security": {
        "label": "Security & Privacy",
        "arxiv_query": "cat:cs.CR",
        "arxiv_cats": ["cs.CR"],
        "wiki": ["Computer security", "Cryptography", "Public-key cryptography", "Blockchain",
                 "Zero-knowledge proof", "Differential privacy", "Malware", "Intrusion detection system",
                 "Transport Layer Security", "Homomorphic encryption", "Side-channel attack",
                 "Information security", "Ransomware", "Multi-factor authentication"],
    },
    "systems": {
        "label": "Distributed Systems & Databases",
        "arxiv_query": "cat:cs.DC OR cat:cs.DB",
        "arxiv_cats": ["cs.DC", "cs.DB", "cs.OS", "cs.PF"],
        "wiki": ["Distributed computing", "Database", "Relational database", "Cloud computing", "MapReduce",
                 "Consensus (computer science)", "NoSQL", "Operating system", "Load balancing (computing)",
                 "Kubernetes", "Data warehouse", "Cache (computing)", "Concurrency control", "Paxos (computer science)"],
    },
    "quantum": {
        "label": "Quantum Physics",
        "arxiv_query": "cat:quant-ph",
        "arxiv_cats": ["quant-ph"],
        "wiki": ["Quantum computing", "Quantum entanglement", "Quantum mechanics", "Quantum error correction",
                 "Qubit", "Quantum cryptography", "Superconducting quantum computing", "Quantum supremacy",
                 "Schrödinger equation", "Quantum field theory", "Bell's theorem", "Quantum teleportation",
                 "Quantum key distribution", "Quantum annealing"],
    },
    "astro": {
        "label": "Astrophysics & Cosmology",
        "arxiv_query": "cat:astro-ph.CO OR cat:astro-ph.GA OR cat:astro-ph.HE OR cat:astro-ph.SR",
        "arxiv_cats": ["astro-ph", "astro-ph.CO", "astro-ph.GA", "astro-ph.HE", "astro-ph.SR", "astro-ph.EP",
                       "astro-ph.IM", "gr-qc"],
        "wiki": ["Physical cosmology", "Dark matter", "Dark energy", "Black hole", "Galaxy", "Big Bang",
                 "Exoplanet", "Gravitational wave", "Neutron star", "Supernova", "Cosmic microwave background",
                 "Stellar evolution", "Milky Way", "Hubble's law"],
    },
    "condmat": {
        "label": "Materials & Condensed Matter",
        "arxiv_query": "cat:cond-mat.mtrl-sci OR cat:cond-mat.str-el OR cat:cond-mat.mes-hall",
        "arxiv_cats": ["cond-mat", "cond-mat.mtrl-sci", "cond-mat.str-el", "cond-mat.mes-hall",
                       "cond-mat.supr-con", "cond-mat.soft", "cond-mat.stat-mech", "physics.app-ph"],
        "wiki": ["Condensed matter physics", "Superconductivity", "Graphene", "Semiconductor",
                 "Topological insulator", "Phase transition", "Ferromagnetism", "Nanotechnology",
                 "Perovskite (structure)", "Lithium-ion battery", "Metamaterial", "Solid-state physics",
                 "Electronic band structure", "Crystal structure"],
    },
    "genomics": {
        "label": "Genomics & Bioinformatics",
        "arxiv_query": "cat:q-bio.GN OR cat:q-bio.QM",
        "arxiv_cats": ["q-bio.GN", "q-bio.QM", "q-bio.MN", "q-bio.BM", "q-bio.PE"],
        "wiki": ["Genomics", "DNA sequencing", "CRISPR", "Bioinformatics", "Gene expression",
                 "Genome-wide association study", "Single-cell sequencing", "Human Genome Project",
                 "Epigenetics", "RNA", "Proteomics", "Metagenomics", "Phylogenetics", "Sequence alignment"],
    },
    "neuro": {
        "label": "Neuroscience",
        "arxiv_query": "cat:q-bio.NC",
        "arxiv_cats": ["q-bio.NC", "physics.med-ph"],
        "wiki": ["Neuroscience", "Neuron", "Synapse", "Brain–computer interface", "Electroencephalography",
                 "Functional magnetic resonance imaging", "Hippocampus", "Neuroplasticity", "Cerebral cortex",
                 "Connectome", "Action potential", "Cognitive neuroscience", "Memory", "Neurotransmitter"],
    },
    "econ": {
        "label": "Economics & Finance",
        "arxiv_query": "cat:econ.GN OR cat:econ.EM OR cat:q-fin.GN OR cat:q-fin.ST OR cat:q-fin.PM",
        "arxiv_cats": ["econ.GN", "econ.EM", "econ.TH", "q-fin.GN", "q-fin.ST", "q-fin.PM", "q-fin.TR",
                       "q-fin.RM", "q-fin.CP", "q-fin.MF", "q-fin.EC"],
        "wiki": ["Economics", "Macroeconomics", "Inflation", "Game theory", "Monetary policy",
                 "Behavioral economics", "Supply and demand", "Financial crisis of 2007–2008",
                 "Gross domestic product", "Econometrics", "Cryptocurrency", "International trade",
                 "Auction theory", "Portfolio theory"],
    },
}

CAT_TO_AREA: dict[str, str] = {}
for _area, _spec in AREAS.items():
    for _c in _spec["arxiv_cats"]:
        CAT_TO_AREA.setdefault(_c, _area)


def areas_for_categories(categories: list[str]) -> list[str]:
    """Map a paper's arXiv categories to the set of taxonomy areas it touches
    (ground truth for multi-topic evaluation). Order-preserving, deduplicated."""
    out: list[str] = []
    for cat in categories:
        area = CAT_TO_AREA.get(cat)
        if area is None and "." in cat:
            area = CAT_TO_AREA.get(cat.split(".")[0])  # e.g. astro-ph.XX -> astro-ph
        if area and area not in out:
            out.append(area)
    return out
