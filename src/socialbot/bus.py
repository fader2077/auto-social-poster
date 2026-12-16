"""Minimal multi-agent runtime: agents talk only through the bus.

Every message is request/response (`await agent.ask(...)` returns the reply), so the
coordinator can follow one announcement end to end without a shared state table.
"""
import logging
from typing import Any, Dict

log = logging.getLogger("bus")


class Bus:
    def __init__(self):
        self.agents: Dict[str, "Agent"] = {}

    def register(self, *agents: "Agent") -> None:
        for agent in agents:
            self.agents[agent.name] = agent
            agent.bus = self

    async def send(self, sender: str, receiver: str, kind: str, payload: Any) -> Any:
        if receiver not in self.agents:
            raise KeyError(f"unknown agent: {receiver}")
        log.info("%s -> %s [%s]", sender, receiver, kind)
        return await self.agents[receiver].handle(kind, payload)


class Agent:
    name = "Agent"
    bus: Bus

    def __init__(self):
        self.log = logging.getLogger(self.name)

    async def ask(self, receiver: str, kind: str, payload: Any = None) -> Any:
        return await self.bus.send(self.name, receiver, kind, payload)

    async def handle(self, kind: str, payload: Any) -> Any:
        raise NotImplementedError(f"{self.name} cannot handle {kind}")
