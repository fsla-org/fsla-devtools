"""THE DESK AS A PROVIDER (docs/specs/router/providers.md#providers; docs/specs/router/router.md#the-desk-worker): its
one unit, `DESK`, the scheduler of its one worker -- every core, one part of the machine's memory budget, every card of
`machine.devices` -- whose container the router's supervisor keeps (`router.DeskWorkers`). It runs CPU work at 0 in its
slots and a GPU step a card of it serves at 0, queued on the serving card that frees first (the worker's entrypoint
takes the first whose GPU lock grants it); a step's memory need is held against the worker's part like its slots
(fsla_devtools.graph.queue). It owns its worker's queue model (its slots, its cards, its memory), in memory alone."""
from __future__ import annotations

from fsla_devtools.graph import queue
from fsla_devtools.graph.providers import DESK, Option, Provider, Step


class DeskProvider(Provider):
    kind = DESK

    @staticmethod
    def serving(entry: dict, s: Step) -> list[dict]:
        """The desk's cards that serve the GPU step (`router.card_serves`: its architecture, its grants -- a quiet host
        among them, what the machine's host agent offers -- and the card it names), in their order."""
        from fsla_devtools.graph import router

        return [c for c in entry.get("cards") or [] if router.card_serves(c, {"properties": s.properties}) is None]

    @staticmethod
    def cards_refuse(entry: dict, s: Step) -> str | None:
        """Why no card of the desk's one worker takes the GPU step, or None: each card's reason (`router.card_serves`),
        one card's alone."""
        from fsla_devtools.graph import router

        why = [(c, router.card_serves(c, {"properties": s.properties})) for c in entry.get("cards") or []]
        if any(w is None for _, w in why):
            return None
        if len(why) == 1:
            return why[0][1]
        return "no card of it serves the step: " + "; ".join(f"card {c['index']}: {w}" for c, w in why)

    def refuses(self, entry: dict, s: Step) -> str | None:
        if s.cpu and not entry.get("cpu"):
            return "it runs no CPU work"
        if not s.cpu and not entry.get("cards"):
            return "it has no GPU: it runs CPU work alone (Bazel's host platform's actions, a test's XML spawn)"
        if not s.cpu:
            why = self.cards_refuse(entry, s)
            if why:
                return why
        whole = entry["capacities"]["memory"]
        if whole and queue.memory_units(entry, s) > whole:
            return (f"it needs {s.memory_mb} MB of memory (EstimatedMemory), more than this worker's whole part of the "
                    f"machine's memory budget, {entry['memory_mb']} MB: its entrypoint would refuse it")
        return None

    def price(self, entry: dict, s: Step, out: Option) -> Option:
        now = self.now()
        out.warm = True
        if not s.cpu:
            #: THE SERVING CARD THAT FREES FIRST (the worker's entrypoint holds the first whose lock grants it)
            out.queue_wait, chosen = min((queue.wait(entry, s, now, self.holds, c), c["index"])
                                         for c in self.serving(entry, s))
            out.card = chosen
        else:
            out.queue_wait = queue.wait(entry, s, now, self.holds)
        card = next((c for c in entry.get("cards") or [] if c["index"] == out.card), None)
        out.price_source = "the desk: 0" + (f" (card {card['index']}, {card['device']['name']}, "
                                            f"{'exclusive' if s.exclusive else 'shared'})" if card else "")
        out.ok = True
        return out

    def lacks(self, entry: dict, properties: dict) -> str:
        from fsla_devtools.graph import router

        if properties.get(router.ARCH_PROPERTY) and entry.get("cards"):
            return self.cards_refuse(entry, Step(0, "", 0, properties=properties)) or "none by its entry"
        return "a GPU" if properties.get(router.ARCH_PROPERTY) else "none by its entry"


__all__ = ["DeskProvider"]
