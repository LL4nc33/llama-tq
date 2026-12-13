<script lang="ts">
	import { ChevronDown } from '@lucide/svelte';
	import { HOME_TILDE, SET_WORKING_DIRECTORY_LABEL } from '#lib/constants/index.ts';
	import { conversationsStore, toolsStore } from '#lib/stores/index.ts';
	import { lastPathSegment } from '#lib/utils/index.ts';

	interface Props {
		/** Opens the chat form's working directory picker. */
		onWorkingDirectoryClick?: () => void;
	}

	let { onWorkingDirectoryClick }: Props = $props();

	const title = $derived(conversationsStore.activeConversation?.name || 'New chat');
	const directory = $derived(
		conversationsStore.activeConversation?.cwd ?? conversationsStore.preferences.pendingCwd
	);
	const showWorkingDirectory = $derived(conversationsStore.preferences.hasEnabledCwdTools());
	// the folder's own name: the full path does not fit between the corner keys
	const directoryLabel = $derived(
		!directory
			? SET_WORKING_DIRECTORY_LABEL
			: directory === toolsStore.serverHome
				? HOME_TILDE
				: lastPathSegment(directory)
	);
</script>

<!-- a phone's chat header, between the menu key and the context gauge: the chat's title and,
     under it, its working directory, which opens the picker -->
<div
	class="sidebar-reveal-pin-top pointer-events-none fixed top-(--corner-control-top) right-16 left-16 z-20 flex h-10 flex-col items-center justify-center text-center"
>
	<p class="w-full truncate text-body leading-5 font-semibold">{title}</p>

	{#if showWorkingDirectory}
		<button
			class="pointer-events-auto inline-flex max-w-full items-center gap-1 text-body-sm leading-4 text-muted-foreground"
			onclick={onWorkingDirectoryClick}
			title={directory ?? undefined}
			type="button"
		>
			<span class="truncate">{directoryLabel}</span>

			<!-- a menu, as an iOS title shows it -->
			<ChevronDown aria-hidden="true" class="size-3 shrink-0 opacity-60" />
		</button>
	{/if}
</div>
