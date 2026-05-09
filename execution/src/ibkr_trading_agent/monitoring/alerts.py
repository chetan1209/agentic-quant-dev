from __future__ import annotations


class AlertDispatcher:
    """Placeholder for Slack, email, SMS, or on-call notifications."""

    def send(self, message: str) -> None:
        raise NotImplementedError("AlertDispatcher.send is not implemented yet.")
