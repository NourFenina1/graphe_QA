# app.py — Démo Graph-RAG Cybersécurité
import os
import re
import pickle
import numpy as np
import pandas as pd
import faiss
import torch
import networkx as nx
import streamlit as st
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="CyberQA — Graph-RAG", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "outputs")

# ---------- Chargement (mis en cache) ----------
@st.cache_resource
def charger():
    df = pd.read_csv(os.path.join(DATA, "labeled_dataset.csv"))
    entites = pd.read_csv(os.path.join(DATA, "entites.csv"))
    emb = np.load(os.path.join(DATA, "embeddings.npy")).astype("float32")

    with open(os.path.join(OUT, "graphe_incident_entite.pkl"), "rb") as f:
        G = pickle.load(f)

    emb_norm = emb.copy()
    faiss.normalize_L2(emb_norm)
    index = faiss.IndexFlatIP(emb_norm.shape[1])
    index.add(emb_norm)

    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    model.eval()

    pos_vers_id = {k: doc_id for k, doc_id in enumerate(df["id"])}
    ent_vers_docs = entites.groupby("entite")["id"].apply(set).to_dict()
    entites_connues = sorted([str(e) for e in entites["entite"].unique()], key=len, reverse=True)
    return df, entites, G, index, tok, model, pos_vers_id, ent_vers_docs, entites_connues

df, entites, G, index, tok, model, pos_vers_id, ent_vers_docs, entites_connues = charger()

# ---------- Encodeur ----------
def encode(texte):
    enc = tok([texte], padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    tokens = out[0]
    m = enc["attention_mask"].unsqueeze(-1).expand(tokens.size()).float()
    vec = torch.sum(tokens * m, 1) / torch.clamp(m.sum(1), min=1e-9)
    vec = torch.nn.functional.normalize(vec, p=2, dim=1)
    return vec.numpy().astype("float32")

# ---------- Recherche ----------
def recherche_vectorielle(question, k=5):
    q = encode(question)
    faiss.normalize_L2(q)
    scores, positions = index.search(q, k)
    out = []
    for score, pos in zip(scores[0], positions[0]):
        ligne = df[df["id"] == pos_vers_id[pos]].iloc[0]
        out.append({"id": int(ligne["id"]), "score": float(score),
                    "question": ligne["question"], "reponse": str(ligne["reponse"]),
                    "categorie": ligne["label_final"]})
    return out

def entites_de_la_question(question):
    q = question.lower()
    trouvees = [e for e in entites_connues
                if len(e) > 2 and re.search(r"(?<![\w-])" + re.escape(e) + r"(?![\w-])", q)]
    return [e for e in trouvees if not any(e != a and e in a.split() for a in trouvees)]

def recherche_graphe(question, k=5):
    es = entites_de_la_question(question)
    if not es:
        return [], []
    compte = {}
    for e in es:
        for doc_id in ent_vers_docs.get(e, []):
            compte[doc_id] = compte.get(doc_id, 0) + 1
    classement = sorted(compte.items(), key=lambda x: -x[1])[:k]
    out = []
    for doc_id, n in classement:
        ligne = df[df["id"] == doc_id].iloc[0]
        out.append({"id": int(doc_id), "entites_communes": n,
                    "question": ligne["question"], "reponse": str(ligne["reponse"]),
                    "categorie": ligne["label_final"]})
    return out, es

def relations_entite(nom, top=8):
    noeud = f"ent_{nom}"
    if noeud not in G:
        return []
    voisins = {}
    for doc in G.neighbors(noeud):
        for autre in G.neighbors(doc):
            if autre != noeud and autre.startswith("ent_"):
                nm = G.nodes[autre]["label"]
                voisins[nm] = voisins.get(nm, 0) + 1
    return sorted(voisins.items(), key=lambda x: -x[1])[:top]

# ---------- LLM (optionnel) ----------
def generer_llm(question, resultats, relations_txt, modele):
    import ollama
    contexte = "\n\n".join(
        f"[Source {i} | {r['categorie']}]\nQ: {r['question']}\nR: {r['reponse'][:700]}"
        for i, r in enumerate(resultats, 1))
    contenu = f"SOURCES:\n{contexte}\n"
    if relations_txt:
        contenu += f"\nGRAPH RELATIONS:\n{relations_txt}\n"
    contenu += f"\nQUESTION: {question}\n\nAnswer:"
    rep = ollama.chat(model=modele, messages=[
        {"role": "system", "content": "You are a cybersecurity assistant. Answer ONLY from the "
         "provided sources. Be concise and technical. Do not invent facts."},
        {"role": "user", "content": contenu}], options={"temperature": 0.2})
    return rep["message"]["content"].strip()

# ================= INTERFACE =================
st.title("🛡️ CyberQA — Analyse d'incidents et Graph-RAG")

onglet_qa, onglet_graphe, onglet_stats = st.tabs(["Question-Réponse", "Graphe", "Classification"])

with onglet_qa:
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_input("Posez une question de cybersécurité (en anglais) :",
                                 "What is the difference between stored and reflected XSS?")
    with col2:
        utiliser_llm = st.checkbox("Réponse générée (LLM)", value=True)
        modele = st.text_input("Modèle Ollama", "llama3.2:3b")

    if st.button("Rechercher", type="primary"):
        es = entites_de_la_question(question)
        mots_rel = ["similar", "related", "affect", "connected", "same", "relationship", "between"]
        relationnelle = bool(es) and any(m in question.lower() for m in mots_rel)

        relations_txt = ""
        if relationnelle:
            st.info(f"Mode graphe — entités détectées : {', '.join(es)}")
            res, _ = recherche_graphe(question)
            lignes = []
            for e in es:
                liens = relations_entite(e, top=6)
                if liens:
                    lignes.append(f"**{e}** → " + ", ".join(f"{n} ({c})" for n, c in liens))
            relations_txt = "\n".join(lignes)
            if relations_txt:
                st.markdown("**Relations dans le graphe :**")
                st.markdown(relations_txt)
        else:
            st.info("Mode vectoriel (recherche sémantique)")
            res = recherche_vectorielle(question)

        if not res:
            st.warning("Aucun passage pertinent trouvé.")
        else:
            if utiliser_llm:
                try:
                    with st.spinner("Génération de la réponse..."):
                        reponse = generer_llm(question, res, relations_txt, modele)
                    st.markdown("### Réponse")
                    st.write(reponse)
                except Exception as e:
                    st.error(f"LLM indisponible ({e}). Affichage du meilleur passage.")
                    st.write(res[0]["reponse"][:900])
            else:
                st.markdown("### Meilleur passage")
                st.write(res[0]["reponse"][:900])

            with st.expander("Sources utilisées"):
                for i, r in enumerate(res, 1):
                    st.markdown(f"**[{i}]** _{r['categorie']}_ — {r['question']}")

with onglet_graphe:
    st.subheader("Explorer les relations d'une entité")
    noeuds_ent = sorted([G.nodes[n]["label"] for n, d in G.nodes(data=True)
                         if d.get("genre") == "entite"])
    choix = st.selectbox("Entité :", noeuds_ent,
                         index=noeuds_ent.index("kerberos") if "kerberos" in noeuds_ent else 0)
    liens = relations_entite(choix, top=15)
    if liens:
        st.bar_chart(pd.DataFrame(liens, columns=["entite", "incidents"]).set_index("entite"))
    graphe_html = os.path.join(OUT, "graphe_interactif.html")
    if os.path.exists(graphe_html):
        with st.expander("Voir le graphe global interactif"):
            st.components.v1.html(open(graphe_html, encoding="utf-8").read(), height=600)

with onglet_stats:
    st.subheader("Répartition des incidents par catégorie")
    st.bar_chart(df["label_final"].value_counts())
    st.subheader("Entités les plus fréquentes")
    top_ent = entites["entite"].value_counts().head(20)
    st.bar_chart(top_ent)