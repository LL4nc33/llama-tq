<script lang="ts">
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import type { Component, Snippet } from 'svelte';

	interface Props {
		icon: Component<{ class?: string }>;
		message: Snippet;
		/** What the decision is about, shown in full between the question and the actions. */
		detail?: Snippet;
		actions: Snippet;
	}

	let { actions, detail, icon: IconComponent, message }: Props = $props();
</script>

<!-- a status card: raised, with the question's icon on a tinted tile -->
<div class="lt-action-card my-2 p-4">
	<div class="mb-3 flex items-center gap-3 text-body-sm">
		<span class="lt-action-card-icon">
			<IconComponent class="{ICON_CLASS_DEFAULT} shrink-0" />
		</span>

		<span>
			{@render message()}
		</span>
	</div>

	{#if detail}
		<div class="min-w-0">
			{@render detail()}
		</div>
	{/if}

	<div class="flex flex-wrap items-center gap-2">
		{@render actions()}
	</div>
</div>
