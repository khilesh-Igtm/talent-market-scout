from .analysis import BatchExtraction, SkillAnalysis, analyse_batches, posting_index
from .brief import BriefDraft, MarketBrief, build_brief
from .models import MARKETS, ScoutState, Settings
from .statistics import MarketStatistics, aggregate


class MarketState(ScoutState, total=False):
    clarification_history: list[dict[str, list[str]]]
    analysis: SkillAnalysis
    statistics: MarketStatistics
    report: MarketBrief


def add_market_nodes(graph, settings: Settings, model):
    extractor = model.with_structured_output(BatchExtraction, method="json_schema")
    writer = model.with_structured_output(BriefDraft, method="json_schema")

    def batch_analysis(state: MarketState):
        return {"analysis": analyse_batches(posting_index(state["postings"]), extractor, settings)}

    def market_statistics(state: MarketState):
        request = state["requirements"]
        currency = request.currency or MARKETS.get(request.country)
        return {"statistics": aggregate(posting_index(state["postings"]), state["analysis"], currency)}

    def generate_brief(state: MarketState):
        return {"report": build_brief(state, posting_index(state["postings"]), state["analysis"], state["statistics"], writer)}

    graph.add_node("batch_analysis", batch_analysis)
    graph.add_node("market_statistics", market_statistics)
    graph.add_node("generate_brief", generate_brief)
    graph.add_edge("finish", "batch_analysis")
    graph.add_edge("batch_analysis", "market_statistics")
    graph.add_edge("market_statistics", "generate_brief")
