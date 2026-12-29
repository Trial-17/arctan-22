/*
 * preload.js de l'application : dit au panneau qu'il n'est pas dans Resolve (link.ts prend le relais).
 * Celui du plugin de Studio charge WorkflowIntegration.node, qui ne répond que dans Studio.
 */
window.__RESOLVE_APP__ = true;
