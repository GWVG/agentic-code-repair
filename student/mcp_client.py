"""MCP client wrapper supporting stdio and streamable HTTP transports."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import threading
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Dict, List, cast

try:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
except ImportError:  # pragma: no cover
    ClientSession = None  # type: ignore[assignment]
    StdioServerParameters = None  # type: ignore[assignment]
    stdio_client = None  # type: ignore[assignment]

try:
    # Support both SDK naming variants across MCP releases.
    from mcp.client.streamable_http import streamable_http_client
except ImportError:  # pragma: no cover
    try:  # pragma: no cover
        from mcp.client.streamable_http import (
            streamablehttp_client as streamable_http_client,
        )
    except ImportError:  # pragma: no cover
        streamable_http_client = None  # type: ignore[assignment]


@dataclass
class ToolSchema:
    """Simplified MCP tool schema representation."""

    name: str
    description: str
    parameters: Dict[str, Any]


class MCPClientWrapper:
    """MCP protocol client with dynamic tool wrappers."""

    def __init__(
        self,
        stdio_command: str = "",
        server_url: str = "",
        env: dict[str, str] | None = None,
    ) -> None:
        """Initialize MCP client wrapper for either stdio or HTTP transport.

        Exactly one transport must be provided.

        Args:
            stdio_command: Shell command to start MCP server (stdio mode).
            server_url: HTTP URL of MCP server (HTTP mode).
            env: Optional environment variables to pass to stdio subprocess.
        """
        if not stdio_command and not server_url:
            raise ValueError(
                "Either stdio_command or server_url must be provided"
            )
        if stdio_command and server_url:
            raise ValueError(
                "Use either stdio_command or server_url, not both"
            )

        self.stdio_command = stdio_command
        self.server_url = server_url.rstrip("/")
        self.env = env if env is not None else os.environ.copy()
        self._mode = "stdio" if stdio_command else "http"

        self._session: Any = None
        self._transport_cm: Any = None
        self._read_stream: Any = None
        self._write_stream: Any = None
        self._tools: List[ToolSchema] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._loop_ready = threading.Event()
        self._connection_task: asyncio.Task[Any] | None = None
        self._shutdown_event: asyncio.Event | None = None
        self._connected_event: asyncio.Event | None = None
        self._connect_error: BaseException | None = None

    def _ensure_loop(self) -> None:
        """Start a dedicated event loop thread if needed."""
        if self._loop is not None and self._loop.is_running():
            return

        self._loop_ready.clear()

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            self._loop_ready.set()
            try:
                loop.run_forever()
            finally:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.close()

        self._loop_thread = threading.Thread(target=_runner, daemon=True)
        self._loop_thread.start()
        self._loop_ready.wait()

    async def connect(self) -> None:
        """Establish MCP connection and discover tools."""
        if ClientSession is None:
            raise RuntimeError("mcp SDK is not available; install mcp[cli]")

        if self._connection_task is not None:
            return

        self._shutdown_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self._connect_error = None
        shutdown_event = self._shutdown_event
        connected_event = self._connected_event
        assert shutdown_event is not None
        assert connected_event is not None

        async def _connection_manager() -> None:
            try:
                if self._mode == "stdio":
                    if stdio_client is None or StdioServerParameters is None:
                        raise RuntimeError(
                            "stdio MCP transport is unavailable"
                        )
                    client_session_cls = cast(Any, ClientSession)
                    stdio_client_fn = cast(Any, stdio_client)
                    stdio_params_cls = cast(Any, StdioServerParameters)
                    args = shlex.split(self.stdio_command)
                    if not args:
                        raise RuntimeError("Invalid stdio command")
                    params = stdio_params_cls(
                        command=args[0],
                        args=args[1:],
                        env=self.env,
                    )
                    async with stdio_client_fn(params) as streams:
                        self._read_stream = streams[0]
                        self._write_stream = streams[1]
                        async with client_session_cls(
                            self._read_stream,
                            self._write_stream,
                        ) as session:
                            self._session = session
                            await self._session.initialize()
                            connected_event.set()
                            await shutdown_event.wait()
                else:
                    if streamable_http_client is None:
                        raise RuntimeError(
                            "streamable HTTP MCP transport is unavailable"
                        )
                    client_session_cls = cast(Any, ClientSession)
                    streamable_http_client_fn = cast(
                        Any, streamable_http_client
                    )
                    async with streamable_http_client_fn(
                        self.server_url
                    ) as streams:
                        self._read_stream = streams[0]
                        self._write_stream = streams[1]
                        async with client_session_cls(
                            self._read_stream,
                            self._write_stream,
                        ) as session:
                            self._session = session
                            await self._session.initialize()
                            connected_event.set()
                            await shutdown_event.wait()
            except BaseException as exc:  # noqa: BLE001
                self._connect_error = exc
                connected_event.set()
                raise
            finally:
                self._session = None
                self._transport_cm = None
                self._read_stream = None
                self._write_stream = None

        self._connection_task = asyncio.create_task(_connection_manager())
        await self._connected_event.wait()
        if self._connect_error is not None:
            task = self._connection_task
            self._connection_task = None
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(Exception):
                    await task
            raise self._connect_error
        await self._discover_tools()

    async def _discover_tools(self) -> None:
        """Populate tool cache from MCP server."""
        raw_tools = await self._session.list_tools()
        parsed: List[ToolSchema] = []
        for tool in raw_tools.tools:
            parsed.append(
                ToolSchema(
                    name=tool.name,
                    description=tool.description or "",
                    parameters=getattr(tool, "inputSchema", {}) or {},
                )
            )
        self._tools = parsed

    async def list_tools(self) -> List[Dict[str, Any]]:
        """Return normalized tool schemas."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self._tools
        ]

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """Invoke tool and normalize text output."""
        result = await self._session.call_tool(name, arguments)
        content = getattr(result, "content", [])
        if isinstance(content, list):
            chunks: List[str] = []
            for item in content:
                text = getattr(item, "text", None)
                if text is None:
                    text = str(item)
                chunks.append(text)
            return "\n".join(chunks).strip()
        return str(result)

    async def disconnect(self) -> None:
        """Close session and transport cleanly."""
        if self._shutdown_event is not None:
            self._shutdown_event.set()

        task = self._connection_task
        self._connection_task = None
        if task is not None:
            try:
                # Do not block forever on transport shutdown.
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.TimeoutError:
                task.cancel()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(task, timeout=1.0)
            except Exception:
                # Best-effort cleanup: disconnect should not crash callers.
                pass

        self._session = None
        self._transport_cm = None
        self._read_stream = None
        self._write_stream = None
        self._shutdown_event = None
        self._connected_event = None
        self._connect_error = None

    def _run_sync(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Run async MCP operations from sync call sites.

        Falls back to a fresh event loop when `asyncio.run` cannot be used
        (for example, when an event loop is already active).
        """
        self._ensure_loop()
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        result = future.result()

        coroutine_code = getattr(coro, "cr_code", None)
        if (
            coroutine_code is not None
            and coroutine_code.co_name == "disconnect"
        ):
            if self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)
            if self._loop_thread is not None:
                self._loop_thread.join(timeout=5)

        return result

    def create_tool_wrappers(self) -> Dict[str, Callable[..., str]]:
        """Create sync callables mapping MCP tools into sandbox namespace."""

        wrappers: Dict[str, Callable[..., str]] = {}

        for tool in self._tools:
            tool_name = tool.name
            props = tool.parameters.get("properties", {})
            parameter_names = list(props.keys())

            def _mk(
                name: str,
                param_names: List[str],
            ) -> Callable[..., str]:
                def _wrapper(*args: Any, **kwargs: Any) -> str:
                    try:
                        arguments = dict(kwargs)
                        if len(args) == 1 and isinstance(args[0], dict):
                            for key, value in args[0].items():
                                if key in arguments:
                                    raise TypeError(
                                        f"multiple values for argument "
                                        f"'{key}'"
                                    )
                                arguments[key] = value
                        else:
                            if len(args) > len(param_names):
                                raise TypeError(
                                    f"{name}() takes at most "
                                    f"{len(param_names)} positional "
                                    f"arguments but {len(args)} were given"
                                )
                            for key, value in zip(param_names, args):
                                if key in arguments:
                                    raise TypeError(
                                        f"multiple values for argument "
                                        f"'{key}'"
                                    )
                                arguments[key] = value

                        return self._run_sync(
                            self.call_tool(name, arguments)
                        )
                    except Exception as exc:  # noqa: BLE001
                        return f"[TOOL ERROR] {name}: {exc}"

                _wrapper.__name__ = name
                _wrapper.__doc__ = f"MCP tool wrapper for {name}"
                return _wrapper

            wrappers[tool_name] = _mk(tool_name, parameter_names)

        return wrappers

    def generate_sandbox_manual(self) -> str:
        """Generate plain-text manual from discovered tool schemas."""
        lines: List[str] = [
            "Sandbox tools: final_answer(answer) is built-in, not MCP.",
        ]

        for tool in self._tools:
            description = tool.description or "No description"
            props = tool.parameters.get("properties", {})
            required = set(tool.parameters.get("required", []))
            if props:
                params = ", ".join(
                    f"{p_name}({p_info.get('type', 'any')},{'req' if p_name in required else 'opt'})"
                    + (
                        f":{p_info.get('description', '')}"
                        if p_info.get("description", "")
                        else ""
                    )
                    for p_name, p_info in props.items()
                )
            else:
                params = "none"
            lines.append(
                f"- {tool.name}: {description} | params: {params} | call {tool.name}(...)"
            )

        return "\n".join(lines).strip() + "\n"
