"""BUILDBUDDY AS A PROVIDER (docs/specs/router/providers.md#providers; docs/specs/router/placement.md#placement): its
unit, `BUILDBUDDY`, is the router's grpc scheduler that forwards a step to BuildBuddy's executors with the key its entry
names, the CPU route's candidate (BuildBuddy's default route, which no placer sees, is NativeLink's alone). It runs CPU
work, never a quiet step (its executors share their hosts), at its plan's price of the run and of the copy's transfer
(`price_dph`, `transfer_usd_per_gb`, 0 by default), queued on `router.remote_jobs` slots; it is unhealthy while its key
file is not usable. It keeps nothing but its queue model, in memory."""
from __future__ import annotations

from fsla_devtools.graph import queue
from fsla_devtools.graph.providers import BUILDBUDDY, Option, Provider, Step


class BuildBuddyProvider(Provider):
    kind = BUILDBUDDY

    def refuses(self, entry: dict, s: Step) -> str | None:
        if s.cpu and not entry.get("cpu"):
            return "it runs no CPU work"
        if not s.cpu:
            return "it has no GPU: it runs CPU work alone (Bazel's host platform's actions, a test's XML spawn)"
        if s.quiet:
            return "BuildBuddy's executors share their hosts: no quiet host"
        return self.key_row(f"{BUILDBUDDY}'s key file", entry["settings"]["key_file"])

    def price(self, entry: dict, s: Step, out: Option) -> Option:
        out.warm = True
        out.queue_wait = queue.wait(entry, s, self.now(), self.holds)
        out.price_dph = float(entry["settings"].get("price_dph") or 0.0)
        per_gb = float(entry["settings"].get("transfer_usd_per_gb") or 0.0)
        out.transfer_money = per_gb * out.absent_bytes / 1e9
        out.price_source = f"its plan: ${out.price_dph:g} a running hour, ${per_gb:g} a GB of transfer"
        out.money = out.price_dph / 3600.0 * out.expected + out.transfer_money
        out.ok = True
        return out

    def lacks(self, entry: dict, properties: dict) -> str:
        from fsla_devtools.graph import router

        return "a GPU" if properties.get(router.ARCH_PROPERTY) else "none by its entry"


__all__ = ["BuildBuddyProvider"]
