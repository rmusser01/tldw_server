"""
Enhanced webhook security validation and permissions.

Provides comprehensive security validation for webhook URLs, domain filtering,
rate limiting, and permission management for webhook operations.
"""

import asyncio
import ipaddress
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from loguru import logger

from tldw_Server_API.app.core.Evaluations.config_manager import get_config
from tldw_Server_API.app.core.Evaluations.webhook_transport import WebhookTarget, send_webhook_request
from tldw_Server_API.app.core.Utils.egress import (
    _host_matches_allowlist,
    _normalize_hostname,
    evaluate_platform_webhook_url_policy,
)

_DNS_TIMEOUT_SECONDS = 3.0


class WebhookSecurityLevel(Enum):
    """Webhook security levels."""
    PERMISSIVE = "permissive"  # Allow most URLs (development)
    STANDARD = "standard"      # Basic security checks (staging)
    STRICT = "strict"          # Full security validation (production)


@dataclass
class WebhookValidationError:
    """Webhook validation error."""
    code: str
    message: str
    severity: str
    field: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "field": self.field
        }


@dataclass
class WebhookValidationResult:
    """Result of webhook validation."""
    valid: bool
    errors: list[WebhookValidationError]
    warnings: list[WebhookValidationError]
    security_score: float  # 0.0 to 1.0
    metadata: dict[str, Any]
    target: WebhookTarget | None = None

    @property
    def has_errors(self) -> bool:
        """Check if validation has errors."""
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        """Check if validation has warnings."""
        return len(self.warnings) > 0


class WebhookSecurityValidator:
    """Validates webhook URLs and configurations for security."""

    def __init__(self):
        """Initialize webhook security validator."""
        # Load security configuration
        self.security_level = WebhookSecurityLevel(
            get_config("webhooks.security.security_level", "standard")
        )

        # URL validation settings
        self.require_https = get_config("webhooks.security.require_https", False)
        self.max_url_length = get_config("webhooks.security.max_url_length", 2048)

        # Domain filtering
        self.allowed_domains = {
            self._normalize_domain(domain)
            for domain in get_config("webhooks.security.allowed_domains", [])
            if domain
        }
        self.blocked_domains = {
            self._normalize_domain(domain)
            for domain in get_config("webhooks.security.blocked_domains", [])
            if domain
        }

        # Rate limiting
        self.max_webhooks_per_user = get_config("webhooks.registration_limits.per_user_max", 10)
        self.max_registrations_per_url = get_config("webhooks.registration_limits.per_url_max", 1)

        # Private network ranges to block (RFC 1918, RFC 4193, etc.)
        self.private_networks = [
            ipaddress.IPv4Network("10.0.0.0/8"),
            ipaddress.IPv4Network("172.16.0.0/12"),
            ipaddress.IPv4Network("192.168.0.0/16"),
            ipaddress.IPv4Network("169.254.0.0/16"),  # Link-local
            ipaddress.IPv4Network("127.0.0.0/8"),    # Loopback
            ipaddress.IPv6Network("::1/128"),        # IPv6 loopback
            ipaddress.IPv6Network("fc00::/7"),       # IPv6 unique local
            ipaddress.IPv6Network("fe80::/10"),      # IPv6 link-local
        ]

        # Blocked ports
        self.blocked_ports = {
            22,    # SSH
            23,    # Telnet
            25,    # SMTP
            53,    # DNS
            110,   # POP3
            143,   # IMAP
            993,   # IMAPS
            995,   # POP3S
            1433,  # SQL Server
            3306,  # MySQL
            5432,  # PostgreSQL
            6379,  # Redis
            11211, # Memcached
            27017, # MongoDB
        }

    async def resolve_safe_delivery_target_async(self, url: str) -> WebhookTarget:
        """Recheck stored destinations on each dispatch, once for all its attempts."""
        validation = await self.validate_webhook_url(url, user_id="", check_connectivity=False)
        if not validation.valid or validation.target is None:
            reason = validation.errors[0].message if validation.errors else "DNS resolution failed"
            raise ValueError(reason)
        return validation.target

    def _raise_if_private_ip(self, ip_addr: ipaddress._BaseAddress) -> None:
        for network in self.private_networks:
            if ip_addr.version == network.version and ip_addr in network:
                raise ValueError(f"Hostname resolves to private IP: {ip_addr}")

    async def validate_webhook_url(
        self,
        url: str,
        user_id: str,
        check_connectivity: bool = True
    ) -> WebhookValidationResult:
        """
        Validate a webhook URL for security and accessibility.

        Args:
            url: Webhook URL to validate
            user_id: User ID for audit logging
            check_connectivity: Whether to test URL connectivity

        Returns:
            Validation result with errors and warnings
        """
        errors = []
        warnings = []
        metadata = {}
        target = None

        try:
            # Basic URL validation
            parsed_url = urlparse(url)
            metadata["parsed_url"] = {
                "scheme": parsed_url.scheme,
                "netloc": parsed_url.netloc,
                "hostname": parsed_url.hostname,
                "port": parsed_url.port,
                "path": parsed_url.path
            }

            # Length check
            if len(url) > self.max_url_length:
                errors.append(WebhookValidationError(
                    code="URL_TOO_LONG",
                    message=f"URL exceeds maximum length of {self.max_url_length} characters",
                    severity="error",
                    field="url"
                ))

            # Scheme validation
            if parsed_url.scheme not in ["http", "https"]:
                errors.append(WebhookValidationError(
                    code="INVALID_SCHEME",
                    message=f"Invalid URL scheme: {parsed_url.scheme}. Only HTTP/HTTPS allowed",
                    severity="error",
                    field="url"
                ))

            # HTTPS requirement
            if self.require_https and parsed_url.scheme != "https":
                if self.security_level == WebhookSecurityLevel.STRICT:
                    errors.append(WebhookValidationError(
                        code="HTTPS_REQUIRED",
                        message="HTTPS is required for webhook URLs in production",
                        severity="error",
                        field="url"
                    ))
                else:
                    warnings.append(WebhookValidationError(
                        code="HTTP_DISCOURAGED",
                        message="HTTP is discouraged. Consider using HTTPS",
                        severity="warning",
                        field="url"
                    ))

            # Hostname validation
            if not parsed_url.hostname:
                errors.append(WebhookValidationError(
                    code="MISSING_HOSTNAME",
                    message="URL must include a valid hostname",
                    severity="error",
                    field="url"
                ))
            if parsed_url.username is not None or parsed_url.password is not None:
                errors.append(WebhookValidationError(
                    "URL_CREDENTIALS", "Webhook URL credentials are not allowed", "error", "url"
                ))

            # Port validation
            port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
            if port in self.blocked_ports:
                errors.append(WebhookValidationError(
                    code="BLOCKED_PORT",
                    message=f"Port {port} is not allowed for webhook URLs",
                    severity="error",
                    field="url"
                ))

            # Domain filtering
            if parsed_url.hostname:
                domain_validation = self._validate_domain(parsed_url.hostname)
                errors.extend(domain_validation["errors"])
                warnings.extend(domain_validation["warnings"])
                metadata.update(domain_validation["metadata"])

            # Path validation
            self._validate_path(parsed_url.path, warnings)

            # Query parameter validation
            if parsed_url.query:
                self._validate_query_params(parsed_url.query, warnings)

            if parsed_url.hostname:
                target = await self._validate_hostname(url, parsed_url.hostname, errors, warnings, metadata)

            if check_connectivity and not errors and parsed_url.hostname:
                connectivity_result = await self._test_connectivity(target)
                metadata["connectivity"] = connectivity_result

                if not connectivity_result["reachable"]:
                    warnings.append(WebhookValidationError(
                        code="CONNECTIVITY_FAILED",
                        message=f"Unable to reach webhook URL: {connectivity_result.get('error', 'Unknown error')}",
                        severity="warning",
                        field="url"
                    ))

        except Exception as e:
            errors.append(WebhookValidationError(
                code="VALIDATION_ERROR",
                message=f"URL validation failed: {str(e)}",
                severity="error",
                field="url"
            ))

        # Calculate security score
        security_score = self._calculate_security_score(url, errors, warnings, metadata)

        # (Optional) Could emit a unified audit event here if desired

        return WebhookValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            security_score=security_score,
            metadata=metadata,
            target=target if not errors else None,
        )

    async def _validate_hostname(
        self,
        url: str,
        hostname: str,
        errors: list[WebhookValidationError],
        warnings: list[WebhookValidationError],
        metadata: dict[str, Any]
    ) -> WebhookTarget | None:
        """Run the shared bounded resolver off-loop, preserving registration warnings."""
        # Check for localhost variations
        localhost_patterns = [
            # Validation denylist literals (not socket bind targets).
            "localhost", "127.0.0.1", "::1", "0.0.0.0",  # nosec B104
            "10.0.", "172.16.", "172.17.", "172.18.", "172.19.",
            "172.20.", "172.21.", "172.22.", "172.23.", "172.24.",
            "172.25.", "172.26.", "172.27.", "172.28.", "172.29.",
            "172.30.", "172.31.", "192.168."
        ]

        hostname_lower = hostname.lower()
        for pattern in localhost_patterns:
            if hostname_lower.startswith(pattern):
                # Block private networks at STANDARD and STRICT levels for security
                if self.security_level in [WebhookSecurityLevel.STANDARD, WebhookSecurityLevel.STRICT]:
                    errors.append(WebhookValidationError(
                        code="PRIVATE_NETWORK",
                        message=f"Private network addresses are not allowed: {hostname}",
                        severity="error",
                        field="url"
                    ))
                else:
                    warnings.append(WebhookValidationError(
                        code="PRIVATE_NETWORK_WARNING",
                        message=f"Private network address detected: {hostname}",
                        severity="warning",
                        field="url"
                    ))
                break

        try:
            literal = ipaddress.ip_address(hostname)
        except ValueError:
            literal = None
        if literal is not None and self.security_level != WebhookSecurityLevel.PERMISSIVE:
            try:
                self._raise_if_private_ip(literal)
            except ValueError:
                errors.append(WebhookValidationError(
                    "PRIVATE_IP", "Hostname resolves to private IP", "error", "url"
                ))
                return None
        if errors:
            return None
        try:
            async with asyncio.timeout(_DNS_TIMEOUT_SECONDS):
                policy = await asyncio.to_thread(evaluate_platform_webhook_url_policy, url)
        except TimeoutError:
            policy = None

        if policy is None or policy.reason_code == "dns_unresolved":
            warnings.append(WebhookValidationError(
                "DNS_RESOLUTION_FAILED", "Failed to resolve hostname", "warning", "url"
            ))
            return None

        metadata["resolved_ips"] = list(policy.resolved_ips)
        try:
            for address in policy.resolved_ips:
                self._raise_if_private_ip(ipaddress.ip_address(address))
        except ValueError:
            if self.security_level == WebhookSecurityLevel.PERMISSIVE:
                warnings.append(WebhookValidationError(
                    "PRIVATE_IP_WARNING", "Hostname resolves to private IP", "warning", "url"
                ))
            else:
                errors.append(WebhookValidationError(
                    "PRIVATE_IP", "Hostname resolves to private IP", "error", "url"
                ))
            return None

        if not policy.allowed or not policy.resolved_ips:
            errors.append(WebhookValidationError(
                "EGRESS_DENIED", policy.reason or "Webhook destination rejected", "error", "url"
            ))
            return None
        return WebhookTarget(url, policy.resolved_ips)

    def _validate_domain(self, hostname: str) -> dict[str, Any]:
        """Validate domain against allow/block lists."""
        errors = []
        warnings = []
        metadata = {"domain_status": "unknown"}
        normalized_hostname = self._normalize_domain(hostname)

        # Check blocked domains
        if self.blocked_domains:
            for blocked_domain in self.blocked_domains:
                normalized_domain = self._normalize_domain(blocked_domain)
                if normalized_domain and self._domain_matches(normalized_hostname, normalized_domain):
                    errors.append(WebhookValidationError(
                        code="BLOCKED_DOMAIN",
                        message=f"Domain is blocked: {hostname}",
                        severity="error",
                        field="url"
                    ))
                    metadata["domain_status"] = "blocked"
                    break

        # Check allowed domains (if specified)
        if self.allowed_domains and metadata["domain_status"] != "blocked":
            domain_allowed = False
            for allowed_domain in self.allowed_domains:
                normalized_domain = self._normalize_domain(allowed_domain)
                if normalized_domain and self._domain_matches(normalized_hostname, normalized_domain):
                    domain_allowed = True
                    metadata["domain_status"] = "allowed"
                    break

            if not domain_allowed:
                errors.append(WebhookValidationError(
                    code="DOMAIN_NOT_ALLOWED",
                    message=f"Domain is not in allowed list: {hostname}",
                    severity="error",
                    field="url"
                ))
                metadata["domain_status"] = "not_allowed"

        if metadata["domain_status"] == "unknown":
            metadata["domain_status"] = "neutral"

        return {
            "errors": errors,
            "warnings": warnings,
            "metadata": metadata
        }

    @staticmethod
    def _normalize_domain(domain: str) -> str:
        return _normalize_hostname(str(domain).strip().strip("."))

    @staticmethod
    def _domain_matches(hostname: str, domain: str) -> bool:
        return _host_matches_allowlist(hostname, (domain,))

    def _validate_path(self, path: str, warnings: list[WebhookValidationError]):
        """Validate URL path for potential issues."""
        # Check for suspicious path patterns
        suspicious_patterns = [
            r'\.\./', r'%2e%2e%2f',  # Directory traversal
            r'<script', r'javascript:', r'vbscript:',  # Script injection
            r'file://', r'ftp://',  # Non-HTTP protocols
        ]

        path_lower = path.lower()
        for pattern in suspicious_patterns:
            if re.search(pattern, path_lower):
                warnings.append(WebhookValidationError(
                    code="SUSPICIOUS_PATH",
                    message="Potentially suspicious path pattern detected",
                    severity="warning",
                    field="url"
                ))
                break

    def _validate_query_params(self, query: str, warnings: list[WebhookValidationError]):
        """Validate URL query parameters."""
        try:
            params = parse_qs(query)

            # Check for excessive parameters
            if len(params) > 20:
                warnings.append(WebhookValidationError(
                    code="EXCESSIVE_PARAMS",
                    message="URL contains excessive query parameters",
                    severity="warning",
                    field="url"
                ))

            # Check for suspicious parameter names
            suspicious_param_names = ['eval', 'exec', 'system', 'cmd', 'shell']
            for param_name in params:
                if param_name.lower() in suspicious_param_names:
                    warnings.append(WebhookValidationError(
                        code="SUSPICIOUS_PARAMETER",
                        message=f"Suspicious parameter name detected: {param_name}",
                        severity="warning",
                        field="url"
                    ))
                    break

        except Exception:
            # Query parsing failed
            warnings.append(WebhookValidationError(
                code="INVALID_QUERY_PARAMS",
                message="Invalid query parameters in URL",
                severity="warning",
                field="url"
            ))

    async def _test_connectivity(self, target: WebhookTarget | None) -> dict[str, Any]:
        """Probe the approved hop only. Never connect to a redirect destination."""
        result: dict[str, Any] = {
            "reachable": False, "response_time_ms": None, "ssl_valid": None, "error": None,
        }
        if target is None:
            result["error"] = "No approved webhook address"
            return result

        started = asyncio.get_running_loop().time()
        try:
            response = await send_webhook_request(target, method="HEAD", timeout=10)
        except (OSError, ValueError, RuntimeError) as exc:
            result["error"] = f"Connectivity test failed: {exc}"
            return result

        result["response_time_ms"] = int((asyncio.get_running_loop().time() - started) * 1000)
        result["status_code"] = response.status_code
        result["reachable"] = True
        if urlparse(target.url).scheme == "https":
            result["ssl_valid"] = True
        if 300 <= response.status_code < 400:
            if response.location:
                result["redirect_location"] = response.location
            result["reachable"] = False
            result["error"] = "Webhook redirect not followed"
        return result

    def _calculate_security_score(
        self,
        url: str,
        errors: list[WebhookValidationError],
        warnings: list[WebhookValidationError],
        metadata: dict[str, Any]
    ) -> float:
        """Calculate security score for the webhook URL."""
        score = 1.0  # Start with perfect score

        # Deduct for errors (major issues)
        for error in errors:
            if error.code in ["PRIVATE_NETWORK", "PRIVATE_IP", "BLOCKED_DOMAIN"]:
                score -= 0.4  # Major security issue
            elif error.code in ["HTTPS_REQUIRED", "BLOCKED_PORT"]:
                score -= 0.3  # Significant security issue
            else:
                score -= 0.2  # General error

        # Deduct for warnings (minor issues)
        for warning in warnings:
            if warning.code in ["PRIVATE_NETWORK_WARNING", "HTTP_DISCOURAGED"]:
                score -= 0.1  # Minor security concern
            else:
                score -= 0.05  # General warning

        # Bonus for good practices
        if url.startswith("https://"):
            score += 0.1

        if metadata.get("domain_status") == "allowed":
            score += 0.1

        if metadata.get("connectivity", {}).get("ssl_valid"):
            score += 0.05

        return max(0.0, min(1.0, score))  # Clamp between 0.0 and 1.0


class WebhookPermissionManager:
    """Manages webhook permissions and ownership."""

    def __init__(self, db_adapter):
        """Initialize permission manager with database adapter."""
        self.db_adapter = db_adapter

    async def check_webhook_permissions(
        self,
        user_id: str,
        webhook_id: Optional[int] = None,
        url: Optional[str] = None,
        action: str = "access"
    ) -> tuple[bool, Optional[str]]:
        """
        Check if user has permission to perform action on webhook.

        Args:
            user_id: User ID
            webhook_id: Webhook ID (optional)
            url: Webhook URL (optional)
            action: Action to check (access, modify, delete)

        Returns:
            Tuple of (has_permission, error_message)
        """
        try:
            with self.db_adapter.transaction():
                if webhook_id:
                    # Check by webhook ID
                    row = self.db_adapter.fetch_one("""
                        SELECT user_id FROM webhook_registrations
                        WHERE id = ? AND active = ?
                    """, (webhook_id, True))
                    if row is None:
                        return False, "Webhook not found"

                    webhook_owner = row.get("user_id") if isinstance(row, dict) else row[0]
                    if webhook_owner != user_id:
                        # (Optional) Could emit a unified audit SECURITY_VIOLATION here
                        return False, "Access denied: not webhook owner"

                elif url:
                    # Check by URL - only check ownership for non-register actions
                    if action != "register":
                        row = self.db_adapter.fetch_one("""
                            SELECT user_id FROM webhook_registrations
                            WHERE user_id = ? AND url = ? AND active = ?
                        """, (user_id, url, True))

                        if not row:
                            return False, "Webhook not found or access denied"

                if action == "register":
                    existing = url and self.db_adapter.fetch_one(
                        "SELECT id FROM webhook_registrations WHERE user_id = ? AND url = ? AND active = ?",
                        (user_id, url, True),
                    )
                    if not existing:
                        error = self.registration_limit_error(user_id, url)
                        if error:
                            return False, error

                return True, None

        except Exception:
            logger.error("Webhook permission check failed")
            # A failed lookup cannot establish a denial or an absent registration.
            raise

    def registration_limit_error(self, user_id: str, url: Optional[str]) -> Optional[str]:
        """Check capacity for one additional active registration in the caller's transaction."""
        max_webhooks = get_config("webhooks.registration_limits.per_user_max", 10)
        if self._get_user_webhook_count(user_id) >= max_webhooks:
            return f"Maximum webhook limit reached ({max_webhooks})"
        if url:
            max_per_url = get_config("webhooks.registration_limits.per_url_max", 1)
            if self._get_url_registration_count(url) >= max_per_url:
                return f"URL already has maximum registrations ({max_per_url})"
        return None

    def _get_user_webhook_count(self, user_id: str) -> int:
        """Get number of active webhooks for user."""
        count = self.db_adapter.fetch_value("""
            SELECT COUNT(*) FROM webhook_registrations
            WHERE user_id = ? AND active = ?
        """, (user_id, True))
        return count or 0

    def _get_url_registration_count(self, url: str) -> int:
        """Get number of active registrations for URL."""
        count = self.db_adapter.fetch_value("""
            SELECT COUNT(*) FROM webhook_registrations
            WHERE url = ? AND active = ?
        """, (url, True))
        return count or 0


# Global instances
webhook_validator = WebhookSecurityValidator()
