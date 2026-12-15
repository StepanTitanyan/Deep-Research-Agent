"""MCP server exposing the corpus to agents: `search` and `open_document`.

Run standalone (e.g. to inspect with the MCP Inspector or to plug into any MCP host):

    python -m dra.mcp_server --exp agentic            # stdio transport
    python -m dra.mcp_server --transport streamable-http

The retrieval settings (retriever, reranker, k) come from the experiment config, so
retriever ablations only change which server the agent talks to, never the agent.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from mcp.server import MCPServer

from .retrieval import Corpus, Retriever

SERVER_INSTRUCTIONS = (
    "Search a collection of Wikipedia paragraphs. Use `search` to find candidate documents "
    "(returns titles + best-matching sentences) and `open_document` to read all sentences of a "
    "document. Sentence ids look like 'Title#3' and are what you cite."
)


def build_server(retrieval_cfg: dict, corpus_path: str) -> MCPServer:
    corpus = Corpus.load(corpus_path)
    retriever = Retriever(corpus, retrieval_cfg)
    retriever.validate()
    default_k = int(retrieval_cfg.get("k", 5))
    # WARNING: at INFO the server floods the console with one line per model-file request
    server = MCPServer("hotpot-wiki-search", instructions=SERVER_INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    def search(query: str, k: int = default_k) -> dict:
        """Search the Wikipedia collection. Returns up to k documents, each with its title (the
        doc_id) and the sentences that best match the query. Use short, specific keyword queries;
        search one entity or fact at a time."""
        k = max(1, min(int(k), 10))
        return {"query": query, "results": retriever.search(query, k)}

    @server.tool()
    def open_document(doc_id: str) -> dict:
        """Open a document by its doc_id (the exact title returned by `search`) and return all of
        its sentences with their citation ids ('Title#i')."""
        doc = retriever.open_document(doc_id)
        if doc is None:
            return {"error": f"No document with doc_id '{doc_id}'. Use a title exactly as returned by search."}
        return doc

    return server


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None, help="experiment name (configs/experiments.yaml)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--retrieval-json", default=os.environ.get("DRA_RETRIEVAL_JSON"),
                    help="retrieval config as JSON (used when launched by the agent)")
    ap.add_argument("--corpus", default=os.environ.get("DRA_CORPUS_PATH"))
    ap.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http", "sse"])
    args = ap.parse_args(argv)
    if args.retrieval_json and args.corpus:
        rcfg, corpus = json.loads(args.retrieval_json), args.corpus
    else:
        from .config import DEFAULT_CONFIG, load_config
        cfg = load_config(args.config or DEFAULT_CONFIG, exp=args.exp)
        rcfg, corpus = cfg["retrieval"], cfg["data"]["corpus_path"]
    server = build_server(rcfg, corpus)
    print(f"[mcp] serving {corpus} via {args.transport}", file=sys.stderr)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
