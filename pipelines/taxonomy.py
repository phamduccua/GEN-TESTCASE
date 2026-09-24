"""
Phân loại chuẩn (taxonomy) các trường hợp kiểm thử — 20 chủ đề.

Đây là NGUỒN CHÂN LÝ DUY NHẤT: prompt chọn chủ đề được sinh ra từ chính cấu trúc
dữ liệu này, và đầu ra của LLM được đối chiếu ngược lại với nó. Nhờ vậy mô hình
không thể bịa ra trường hợp nằm ngoài danh sách, và độ phủ trở thành đại lượng
đếm được: "bài này khớp 6 chủ đề, 34 trường hợp".

Mỗi trường hợp mang một gợi ý `scale` (max | min | any) — quy mô mà nó đòi hỏi.
Đây là thứ THAY THẾ cho ba nhãn positive/negative/performance cũ, vì quy mô mới
là chiều dự báo được family nào bắt được lời giải sai.
"""

from __future__ import annotations

# (mã trường hợp, tên hiển thị, quy mô mà trường hợp này đòi hỏi)
#
# `scale` THAY CHO `category` cũ. Ba nhãn positive/negative/performance đã bị bỏ:
# đo trên dữ liệu thật, chúng không dự báo được family nào bắt được lời giải sai
# (nhóm `negative` chứa cả family 18 MB giết 2 lẫn family 3 KB giết 0), trong khi
# QUY MÔ tách hoàn hảo — mọi family >= 1 MB đều bắt được, mọi family < 1 MB đều không.
#   "max"  trường hợp chỉ có ý nghĩa ở kích thước cực đại
#   "min"  trường hợp là về instance nhỏ nhất hợp lệ
#   "small" instance NGẮN (vài đơn vị trên cận dưới) nhưng không ghim ở đúng cận
#          dưới — cho các lỗi logic chỉ lộ ra ở cấu trúc nhỏ, chặt (bài chuỗi)
#   "any"  kích thước không phải bản chất; đẩy lên lớn vẫn tốt hơn
Case = tuple[str, str, str]

THEMES: dict[str, dict] = {
    "boundary": {
        "title": "Boundary & Constraints (Giá trị biên)",
        "when": "luôn áp dụng — mọi bài đều có ràng buộc kích thước và giá trị",
        "cases": [
            ("minimum", "Minimum", "min"),
            ("near_minimum", "Near minimum", "min"),
            ("maximum", "Maximum", "max"),
            ("near_maximum", "Near maximum", "max"),
            ("extreme_values", "Extreme values", "any"),
            ("mixed_extremes", "Mixed extremes", "any"),
            ("boundary_combinations", "Boundary combinations", "any"),
            ("exactly_limit", "Exactly limit", "any"),
            ("just_below_limit", "Just below limit", "any"),
            ("just_above_limit", "Just above limit", "any"),
        ],
    },
    "degenerate": {
        "title": "Degenerate & Corner Cases (Trường hợp suy biến)",
        "when": "luôn áp dụng — mọi cấu trúc đều có dạng suy biến của nó",
        "cases": [
            ("empty_structure", "Empty structure", "min"),
            ("single_element", "Single element", "min"),
            ("two_elements", "Two elements", "min"),
            ("single_unique_value", "Single unique value", "any"),
            ("all_identical", "All identical", "any"),
            ("all_zero", "All zero", "any"),
            ("all_maximum", "All maximum", "any"),
            ("one_different", "One different element", "any"),
            ("exactly_one_solution", "Exactly one solution", "any"),
            ("multiple_solutions", "Multiple solutions", "any"),
            ("no_solution", "No solution", "any"),
            ("trivial_instance", "Trivial instance", "min"),
        ],
    },
    "distribution": {
        "title": "Data Distribution (Phân bố dữ liệu)",
        "when": "đầu vào có một dãy/tập giá trị mà phân bố ảnh hưởng tới thuật toán",
        "cases": [
            ("random", "Random", "any"),
            ("uniform", "Uniform", "any"),
            ("duplicate_heavy", "Duplicate-heavy", "any"),
            ("unique", "Unique", "any"),
            ("gaussian", "Gaussian", "any"),
            ("zipf", "Zipf/Power-law", "any"),
            ("exponential", "Exponential", "any"),
            ("heavy_tail", "Heavy-tail", "any"),
            ("bimodal", "Bimodal", "any"),
            ("clustered", "Clustered", "any"),
            ("outlier", "Outlier", "any"),
            ("sorted", "Sorted", "any"),
            ("reverse_sorted", "Reverse sorted", "any"),
            ("nearly_sorted", "Nearly sorted", "any"),
            ("alternating", "Alternating", "any"),
            ("cyclic_shift", "Cyclic shift", "any"),
            ("block_sorted", "Block sorted", "any"),
            ("grouped_values", "Grouped values", "any"),
            ("random_permutation", "Random permutation", "any"),
        ],
    },
    "graph": {
        "title": "Graph & Tree (Đồ thị và cây)",
        "when": "đầu vào là đồ thị, cây, hoặc quan hệ kề / cha-con",
        "cases": [
            ("empty_graph", "Empty graph", "min"),
            ("single_node", "Single node", "min"),
            ("disconnected", "Disconnected graph", "any"),
            ("connected", "Connected graph", "any"),
            ("sparse", "Sparse graph", "any"),
            ("dense", "Dense graph", "max"),
            ("complete", "Complete graph", "max"),
            ("multigraph", "Multigraph", "any"),
            ("self_loop", "Self-loop", "any"),
            ("parallel_edges", "Parallel edges", "any"),
            ("star", "Star graph", "any"),
            ("chain_bamboo", "Chain/Bamboo tree", "max"),
            ("caterpillar", "Caterpillar tree", "any"),
            ("balanced_tree", "Balanced tree", "any"),
            ("complete_binary_tree", "Complete binary tree", "any"),
            ("random_tree", "Random tree", "any"),
            ("forest", "Forest", "any"),
            ("bipartite", "Bipartite graph", "any"),
            ("dag", "DAG", "any"),
            ("sparse_dag", "Sparse DAG", "any"),
            ("dense_dag", "Dense DAG", "max"),
            ("cycle_heavy", "Cycle-heavy", "any"),
            ("negative_cycle", "Negative cycle", "any"),
            ("zero_weight_cycle", "Zero-weight cycle", "any"),
            ("equal_weight", "Equal-weight graph", "any"),
            ("negative_edges", "Negative edges", "any"),
            ("multi_shortest_paths", "Multiple shortest paths", "any"),
            ("bridge_heavy", "Bridge-heavy", "any"),
            ("articulation_heavy", "Articulation-heavy", "any"),
            ("giant_scc", "Giant SCC", "max"),
            ("many_sccs", "Many SCCs", "any"),
            ("giant_plus_isolated", "One giant component + isolated vertices", "any"),
        ],
    },
    "grid": {
        "title": "Grid / Matrix (Lưới)",
        "when": "đầu vào là lưới hai chiều, bản đồ, ma trận",
        "cases": [
            ("grid_1x1", "1×1", "min"),
            ("row_1xn", "1×N", "any"),
            ("col_nx1", "N×1", "any"),
            ("checkerboard", "Checkerboard", "any"),
            ("fully_blocked", "Fully blocked", "any"),
            ("fully_open", "Fully open", "max"),
            ("single_obstacle", "Single obstacle", "min"),
            ("sparse_obstacles", "Sparse obstacles", "any"),
            ("dense_obstacles", "Dense obstacles", "any"),
            ("random_obstacles", "Random obstacles", "any"),
            ("labyrinth", "Labyrinth", "max"),
            ("spiral", "Spiral", "max"),
            ("narrow_corridor", "Narrow corridor", "any"),
            ("disconnected_rooms", "Multiple disconnected rooms", "any"),
            ("border_only_path", "Border-only path", "any"),
            ("diagonal_only", "Diagonal-only pattern", "any"),
        ],
    },
    "geometry": {
        "title": "Geometry (Hình học)",
        "when": "đầu vào có toạ độ, điểm, đoạn thẳng, đa giác, đường tròn",
        "cases": [
            ("collinear", "Collinear points", "any"),
            ("nearly_collinear", "Nearly collinear", "any"),
            ("duplicate_points", "Duplicate points", "any"),
            ("overlapping", "Overlapping objects", "any"),
            ("coincident_endpoints", "Coincident endpoints", "any"),
            ("axis_aligned", "Vertical/Horizontal lines", "any"),
            ("parallel_lines", "Parallel lines", "any"),
            ("nearly_parallel", "Nearly parallel lines", "any"),
            ("convex_polygon", "Convex polygon", "any"),
            ("concave_polygon", "Concave polygon", "any"),
            ("self_intersecting", "Self-intersecting polygon", "any"),
            ("tangent_circles", "Tangent circles", "any"),
            ("nearly_tangent", "Nearly tangent circles", "any"),
            ("huge_coordinates", "Huge coordinates", "any"),
            ("tiny_coordinates", "Tiny coordinates", "min"),
            ("mixed_huge_tiny", "Mixed huge/tiny coordinates", "any"),
        ],
    },
    "strings": {
        "title": "Strings (Chuỗi)",
        "when": "đầu vào có xâu ký tự",
        "cases": [
            ("empty_string", "Empty string", "min"),
            ("single_char", "Single character", "min"),
            ("binary_alphabet", "Binary alphabet", "any"),
            ("small_alphabet", "Small alphabet", "any"),
            ("full_alphabet", "Full alphabet", "any"),
            ("extended_charset", "Unicode/extended charset (nếu cho phép)", "any"),
            ("periodic", "Periodic strings", "any"),
            ("alternating_string", "Alternating strings", "any"),
            ("palindrome", "Palindrome", "any"),
            ("almost_palindrome", "Almost palindrome", "any"),
            ("prefix_free", "Prefix-free", "any"),
            ("suffix_free", "Suffix-free", "any"),
            ("long_common_prefix", "Long common prefix", "max"),
            ("long_common_suffix", "Long common suffix", "max"),
            ("highly_repetitive", "Highly repetitive", "max"),
            ("long_identical_substring", "Long identical substring", "max"),
            ("random_strings", "Random strings", "any"),
            # Lỗi bài chuỗi thường là lỗi LOGIC, lộ ra ở chuỗi NGẮN có cấu trúc chặt,
            # không phải ở chuỗi ngẫu nhiên dài. Đo trên 1109_B: 81/83 test tự sinh
            # dài > 10 ký tự (hầu hết 26 chữ cái), trong khi 20/29 test của
            # CodeContests-O <= 13 ký tự trên bảng chữ 1–3 ký tự — và bộ đó bắt
            # được nhiều lời giải sai hơn hẳn.
            ("short_tiny_alphabet", "Short strings over a 1–3 letter alphabet "
                                    "(enumerate all of them if the file holds many testcases)", "small"),
            ("odd_even_length", "Same structure at both odd and even length", "small"),
            ("center_differs", "All characters equal except the center one", "small"),
            ("edge_differs", "All characters equal except one near the ends", "small"),
            # "small", không phải "any": đo trên 1109_B, `uguuguuguugu` (12 ký tự)
            # một mình bắt 34 lời giải sai mà bộ tự sinh bỏ lọt, trong khi các
            # family tuần hoàn/xen kẽ dài > 2000 ký tự không bắt được lời giải nào
            # trong số đó. Đẩy lên lớn làm mất đúng tính chất cần kiểm.
            ("nested_halves", "Self-similar string: halves equal, recursively "
                              "(e.g. abaaba, abacabaabacaba)", "small"),
            ("rotation_structure", "Rotations: power of a shorter string vs primitive string "
                                   "(e.g. a rotation equal to the string itself)", "small"),
            ("answer_transition", "Smallest instances at which the answer changes value", "small"),
        ],
    },
    "number_theory": {
        "title": "Number Theory & Arithmetic (Toán học)",
        "when": "bài liên quan tới chia hết, ước/bội, nguyên tố, luỹ thừa, đồng dư",
        "cases": [
            ("zero", "Zero", "min"),
            ("one", "One", "min"),
            ("negative_numbers", "Negative numbers", "any"),
            ("positive_numbers", "Positive numbers", "any"),
            ("primes", "Primes", "any"),
            ("prime_powers", "Prime powers", "any"),
            ("highly_composite", "Highly composite numbers", "any"),
            ("coprime", "Coprime numbers", "any"),
            ("powers_of_two", "Powers of two", "any"),
            ("perfect_squares", "Perfect squares", "any"),
            ("perfect_cubes", "Perfect cubes", "any"),
            ("fibonacci", "Fibonacci numbers", "any"),
            ("consecutive", "Consecutive numbers", "any"),
            ("large_prime_gaps", "Large prime gaps", "any"),
            ("gcd_corner", "GCD corner cases", "any"),
            ("lcm_overflow", "LCM overflow", "any"),
            ("modular_boundary", "Modular boundary (MOD−1, MOD, MOD+1)", "any"),
            ("mod_one", "Mod = 1", "min"),
            ("prime_modulus", "Prime modulus", "any"),
            ("composite_modulus", "Composite modulus", "any"),
        ],
    },
    "interval": {
        "title": "Interval / Range (Đoạn và khoảng)",
        "when": "đầu vào có đoạn, khoảng, hoặc truy vấn [l, r]",
        "cases": [
            ("point_interval", "Point interval", "min"),
            ("nested", "Nested intervals", "any"),
            ("disjoint", "Disjoint intervals", "any"),
            ("fully_overlapping", "Fully overlapping intervals", "any"),
            ("partial_overlap", "Partial overlap", "any"),
            ("same_endpoints", "Same endpoints", "any"),
            ("shared_endpoint", "Shared endpoint", "any"),
            ("huge_interval", "Huge interval", "max"),
            ("tiny_interval", "Tiny interval", "min"),
            ("random_intervals", "Random intervals", "any"),
        ],
    },
    "bitmask": {
        "title": "Bitmask / Bit Operations",
        "when": "bài dùng phép toán bit, tập con, hoặc trạng thái mã hoá theo bit",
        "cases": [
            ("all_bits_zero", "All bits zero", "min"),
            ("all_bits_one", "All bits one", "any"),
            ("single_bit", "Single bit set", "min"),
            ("highest_bit", "Highest bit only", "any"),
            ("lowest_bit", "Lowest bit only", "any"),
            ("alternating_bits", "Alternating bits", "any"),
            ("random_bitmask", "Random bitmask", "any"),
            ("dense_bitmask", "Dense bitmask", "max"),
            ("sparse_bitmask", "Sparse bitmask", "any"),
        ],
    },
    "stateful": {
        "title": "Dynamic Update / Stateful Problems",
        "when": "bài có truy vấn cập nhật, trạng thái thay đổi theo thời gian",
        "cases": [
            ("repeated_update", "Repeated update", "max"),
            ("repeated_query", "Repeated query", "max"),
            ("alternating_update_query", "Alternating update/query", "any"),
            ("update_same_position", "Update same position", "any"),
            ("update_whole_range", "Update whole range", "max"),
            ("empty_update", "Empty update", "min"),
            ("boundary_update", "Boundary update", "any"),
            ("state_reset", "State reset", "any"),
            ("repeated_state", "Repeated state", "any"),
            ("cycle_state", "Cycle state", "any"),
            ("dead_state", "Dead state", "any"),
            ("oscillation", "Oscillation", "any"),
        ],
    },
    "execution": {
        "title": "Execution & Performance (Hiệu năng)",
        "when": "luôn áp dụng — mọi bài đều có giới hạn thời gian và bộ nhớ",
        "cases": [
            ("many_small_tests", "Many small tests", "max"),
            ("one_huge_test", "One huge test", "max"),
            ("stress_test", "Stress test", "max"),
            ("memory_killer", "Memory killer", "max"),
            ("cache_killer", "Cache killer", "max"),
            ("deep_recursion", "Deep recursion", "max"),
            ("stack_overflow", "Stack overflow", "max"),
            ("initialization_killer", "Initialization killer", "max"),
            ("state_leakage", "State leakage (không reset biến)", "any"),
            ("intermediate_overflow", "Intermediate overflow", "any"),
            ("input_parsing_corner", "Input parsing corner cases", "any"),
            ("output_format_corner", "Output formatting corner cases", "any"),
            ("worst_case_complexity", "Worst-case complexity", "max"),
            ("large_io", "Large I/O", "max"),
        ],
    },
    "numerical": {
        "title": "Numerical Robustness (Độ ổn định số học)",
        "when": "luôn xét — chọn những mục khớp với phép toán mà oracle thực hiện",
        "cases": [
            ("addition_overflow", "Addition overflow", "any"),
            ("multiplication_overflow", "Multiplication overflow", "any"),
            ("prefix_sum_overflow", "Prefix-sum overflow", "any"),
            ("cross_product_overflow", "Cross-product overflow", "any"),
            ("area_overflow", "Area overflow", "any"),
            ("exponent_overflow", "Exponent overflow", "any"),
            ("integer_division", "Integer division", "any"),
            ("modulo_wraparound", "Modulo wrap-around", "any"),
            ("float_precision", "Floating-point precision", "any"),
            ("float_comparison", "Floating-point comparison", "any"),
            ("epsilon_boundary", "Epsilon boundary", "any"),
            ("catastrophic_cancellation", "Catastrophic cancellation", "any"),
        ],
    },
    "traps": {
        "title": "Logic & Algorithm Traps (Bẫy thuật toán)",
        "when": "luôn xét — chọn những bẫy khớp với thuật toán mà oracle dùng",
        "cases": [
            ("greedy_killer", "Greedy killer", "any"),
            ("dp_killer", "DP killer", "any"),
            ("binary_search_killer", "Binary search killer", "any"),
            ("two_pointers_killer", "Two-pointers killer", "any"),
            ("sliding_window_killer", "Sliding window killer", "any"),
            ("prefix_suffix_trap", "Prefix/Suffix trap", "any"),
            ("tie_breaking", "Tie-breaking", "any"),
            ("comparator_trap", "Comparator trap", "any"),
            ("stable_ordering", "Stable ordering", "any"),
            ("monotonicity_violation", "Monotonicity violation", "any"),
            ("coord_compression_trap", "Coordinate compression trap", "any"),
            ("hash_collision", "Hash collision", "any"),
            ("randomized_killer", "Randomized algorithm killer", "any"),
            ("incorrect_pruning", "Incorrect pruning", "any"),
            ("incorrect_memoization", "Incorrect memoization", "any"),
        ],
    },
    "scheduling": {
        "title": "Scheduling / Optimization Patterns",
        "when": "bài về xếp lịch, chọn tối ưu, gán trọng số / chi phí / lợi nhuận",
        "cases": [
            ("equal_deadlines", "Equal deadlines", "any"),
            ("equal_weights", "Equal weights", "any"),
            ("equal_profits", "Equal profits", "any"),
            ("equal_finish_times", "Equal finish times", "any"),
            ("identical_costs", "Identical costs", "any"),
            ("dense_ties", "Dense ties", "any"),
            ("many_optimal", "Many optimal solutions", "any"),
        ],
    },
    "search_space": {
        "title": "Search Space (Không gian tìm kiếm)",
        "when": "lời giải phải duyệt / quay lui / tìm kiếm trên không gian trạng thái",
        "cases": [
            ("many_dead_ends", "Many dead ends", "max"),
            ("single_narrow_path", "Single narrow path", "any"),
            ("huge_branching", "Huge branching factor", "max"),
            ("exponential_choices", "Exponentially many choices", "max"),
            ("deep_search_tree", "Deep search tree", "max"),
            ("wide_search_tree", "Wide search tree", "max"),
        ],
    },
    "output": {
        "title": "Output / Validator Cases",
        "when": "luôn xét — quyết định bộ test có chấm được bằng so khớp chuỗi không",
        "cases": [
            ("unique_answer", "Unique answer", "any"),
            ("multiple_valid_answers", "Multiple valid answers", "any"),
            ("lexicographically_smallest", "Lexicographically smallest answer", "any"),
            ("any_optimal", "Any optimal answer", "any"),
            ("approximate_answer", "Approximate answer", "any"),
            ("special_judge", "Special Judge cases", "any"),
            ("output_ordering", "Output ordering requirements", "any"),
        ],
    },
    "randomized": {
        "title": "Randomized / Adversarial",
        "when": "lời giải có thể dùng hash, pivot ngẫu nhiên, hoặc xác suất",
        "cases": [
            ("adversarial_seed", "Adversarial seed", "any"),
            ("worst_case_hash", "Worst-case hash input", "max"),
            ("worst_case_pivot", "Worst-case pivot", "max"),
            ("duplicate_hashes", "Duplicate hashes", "any"),
            ("equal_probabilities", "Equal probabilities", "any"),
            ("skewed_probabilities", "Highly skewed probabilities", "any"),
        ],
    },
    "combination": {
        "title": "Combination / Hybrid Cases",
        "when": "luôn áp dụng — nhóm bắt được nhiều lời giải sai nhất",
        "cases": [
            ("boundary_degenerate", "Boundary + Degenerate", "any"),
            ("max_duplicate_heavy", "Maximum + Duplicate-heavy", "max"),
            ("max_chain_tree", "Maximum + Chain tree", "max"),
            ("dense_equal_weights", "Dense + Equal weights", "max"),
            ("disconnected_no_solution", "Disconnected + No solution", "any"),
            ("mixed_extremes_overflow", "Mixed extremes + Overflow", "any"),
            ("random_outliers", "Random + Outliers", "any"),
            ("geometry_precision", "Geometry + Precision", "any"),
            ("graph_negative_edges", "Graph + Negative edges", "any"),
            ("domain_algo_trap", "Domain-specific + Algorithm trap", "any"),
            ("multi_factor", "Multi-factor adversarial", "any"),
        ],
    },
    "implementation": {
        "title": "Implementation & State Reset (Lỗi cài đặt và reset trạng thái)",
        "when": "bài có NHIỀU testcase (T>1) hoặc lời giải dễ dính lỗi cài đặt / "
                "không reset trạng thái giữa các test — nhóm này chỉ lộ ra khi một "
                "lần chạy phải xử lý nhiều instance liên tiếp",
        "cases": [
            # Không reset dữ liệu giữa các testcase
            ("state_not_reset", "Marker/DSU/Fenwick/SegTree/Trie/hashmap not reset between tests", "any"),
            # Nhiều test liên tiếp — điều kiện để mọi lỗi reset lộ ra
            ("multi_testcase", "Multiple testcases (T>1), small interleaved with large", "max"),
            # Hash / Bucket
            ("hash_bucket_collision", "Hash collision, many keys in one bucket, small hash modulo", "any"),
            # Global / Static
            ("global_not_reinit", "Global variable not reinitialized", "any"),
            ("static_persists", "Static variable keeps value between calls", "any"),
            # Memoization
            ("memo_not_cleared", "DP cache not cleared between testcases", "any"),
            # Containers
            ("priority_queue_leftover", "Priority queue retains old elements", "any"),
            ("queue_stack_not_cleared", "Queue/stack/deque not cleared before new test", "any"),
            ("vector_not_cleared", "Vector not cleared, wrong resize()", "any"),
            ("map_set_not_cleared", "Map/set not cleared", "any"),
            # Graph
            ("adjacency_not_cleared", "Adjacency list not cleared between tests", "any"),
            ("coloring_leftover", "Graph coloring left over", "any"),
            ("visited_not_reset", "DFS/BFS visited still marked", "any"),
            # Mảng cộng dồn
            ("prefix_sum_not_reset", "Prefix-sum not reset", "any"),
            ("difference_array_leftover", "Difference array retains data", "any"),
            ("frequency_not_reset", "Frequency count not reset", "any"),
            # Cấu trúc dữ liệu
            ("lazy_not_cleared", "Lazy propagation tag not cleared", "any"),
            ("segtree_node_leftover", "Segment tree node retains old value", "any"),
            ("fenwick_not_reset", "Fenwick tree (BIT) not reset", "any"),
            ("dsu_not_reset", "DSU parent/size/rank not reset", "any"),
            ("trie_node_leftover", "Trie old nodes remain", "any"),
            ("rollback_leftover", "Rollback stack retains data", "any"),
            # Trạng thái thuật toán
            ("seed_fixed_or_unreset", "Randomized seed fixed or not reset", "any"),
            ("coord_compress_leftover", "Coordinate compression vector holds previous testcase data", "any"),
            ("binsearch_ans_not_reset", "Binary search answer variable not reset", "any"),
            ("greedy_state_leftover", "Greedy state variable left over", "any"),
            ("dp_not_reinit", "DP array not reset to INF/-1", "any"),
            ("recursive_global", "Global variable inside recursion", "any"),
            # Số thực
            ("eps_multi_testcase", "EPS unsuitable across many testcases", "any"),
            # Đọc / ghi
            ("parser_buffer_leftover", "String parser buffer holds old characters", "any"),
            ("mixed_getline_cin", "Input parser mixes getline and cin", "any"),
            ("eof_handling", "EOF handling: reads too much/too little at last test", "any"),
            # Chỉ số
            ("index_confusion", "Mixing 0-index and 1-index", "any"),
            ("off_by_one", "Off-by-one on left/right boundary", "any"),
            # Số học
            ("int_overflow", "int overflow, needs long long", "any"),
            ("unsigned_negative", "Unsigned compared with a negative value", "any"),
            ("modulo_negative", "Modulo of a negative number", "any"),
            ("divide_by_zero", "Division by zero", "any"),
            # Cấu trúc rỗng / iterator
            ("pop_empty", "Pop/top on an empty queue or stack", "any"),
            ("iterator_invalid_after_erase", "Iterator invalidated after erase", "any"),
            # Sắp xếp
            ("comparator_weak_ordering", "Comparator violating strict weak ordering", "any"),
            ("stable_sort_dependency", "Depends on sort stability", "any"),
            ("duplicate_elements", "Many equal elements", "any"),
            # Bộ nhớ / an toàn
            ("memory_reuse_garbage", "Reused memory holds garbage", "any"),
            ("uninitialized_variable", "Local variable not assigned", "any"),
            ("dangling_pointer", "Dangling pointer", "any"),
            ("invalid_reference", "Reference to a destroyed object", "any"),
            ("array_out_of_bounds", "Out-of-array access", "any"),
            ("recursion_stack_overflow", "Deep recursion causing stack overflow", "max"),
            # Trường hợp xấu nhất
            ("worst_case_complexity", "Data forcing worst-case time complexity", "max"),
            ("worst_case_hash", "String producing many hash collisions", "max"),
            ("worst_case_quicksort", "Already-sorted data (quicksort worst case)", "max"),
            ("worst_case_bst", "Insertion in increasing/decreasing order (BST worst case)", "max"),
            # Số thực / chuỗi / định dạng
            ("floating_precision", "Two very close numbers", "any"),
            ("unicode_whitespace", "Empty, all-whitespace, or special-character strings", "any"),
            ("output_format", "Trailing whitespace, blank last line", "any"),
        ],
    },
}

# Các chủ đề áp dụng cho MỌI bài, không phụ thuộc kiểu dữ liệu đầu vào: mọi bài
# đều có ràng buộc, đều có dạng suy biến, đều có giới hạn thời gian, đều có thể
# dính bẫy thuật toán, và đều cần biết đáp án có duy nhất hay không.
ALWAYS_APPLICABLE = ("boundary", "degenerate", "execution", "traps",
                     "numerical", "output", "combination")

VALID_SCALES = ("max", "min", "small", "any")
VALID_PRIORITIES = ("high", "medium", "low")

# Các trường hợp mà không gian đầu vào hợp lệ THỰC SỰ chỉ là một điểm (hoặc gần
# như vậy): "tất cả giá trị ở cực đại", "mảng rỗng", "lưới 1×1", "mọi bit bằng 0".
# Với chúng, đòi hỏi K tệp khác nhau là đòi hỏi điều bất khả thi — đã quan sát
# `degenerate.all_maximum` đốt cả hai lượt sửa vào cổng ngẫu nhiên hoá tĩnh rồi
# vẫn hardcode, vì theo định nghĩa nó phải hardcode.
#
# Với nhóm này, pipeline BỎ QUA vòng ép sinh lại và chỉ khử trùng lặp: giữ một
# tệp, xoá phần còn lại. Một test đúng còn hơn năm bản sao của nó.
SINGLE_INSTANCE_CASES = frozenset({
    "boundary.minimum",
    "degenerate.empty_structure", "degenerate.single_element",
    "degenerate.two_elements", "degenerate.all_zero", "degenerate.all_maximum",
    "degenerate.trivial_instance",
    "graph.empty_graph", "graph.single_node",
    "grid.grid_1x1", "grid.fully_blocked", "grid.fully_open",
    "strings.empty_string", "strings.single_char",
    "bitmask.all_bits_zero", "bitmask.all_bits_one",
    "interval.point_interval",
    "number_theory.zero", "number_theory.one",
})


def is_single_instance(taxonomy_key: str) -> bool:
    return str(taxonomy_key or "") in SINGLE_INSTANCE_CASES


# Các trường hợp mà GIÁ TRỊ GIỐNG NHAU BÊN TRONG một tệp chính là yêu cầu của
# case — "mọi phần tử bằng nhau", "trọng số bằng nhau", "nhiều bản trùng lặp".
#
# Cổng đa dạng nội tệp phạt đúng những family này: nó thấy mọi dòng dữ liệu
# giống hệt nhau và kết luận bộ sinh lười, trong khi đó chính là điều case yêu
# cầu. Đo được: cả `degenerate.all_identical`, `scheduling.equal_weights` lẫn
# `distribution.duplicate_heavy` đều bị chặn oan.
#
# Khác với SINGLE_INSTANCE_CASES: ở đây các TỆP vẫn phải khác nhau (giá trị được
# lặp lại là một giá trị ngẫu nhiên khác nhau mỗi lần chạy), chỉ có đa dạng
# TRONG một tệp là không áp dụng.
UNIFORM_VALUE_CASES = frozenset({
    "degenerate.all_identical", "degenerate.all_zero", "degenerate.all_maximum",
    "degenerate.single_unique_value",
    "distribution.duplicate_heavy", "distribution.grouped_values",
    "scheduling.equal_deadlines", "scheduling.equal_weights",
    "scheduling.equal_profits", "scheduling.equal_finish_times",
    "scheduling.identical_costs", "scheduling.dense_ties",
    "graph.equal_weight", "graph.zero_weight_cycle",
    "bitmask.all_bits_zero", "bitmask.all_bits_one",
    "strings.periodic", "strings.highly_repetitive",
    "strings.long_identical_substring", "strings.single_char",
    "strings.center_differs", "strings.edge_differs",
    "grid.fully_open", "grid.fully_blocked", "grid.checkerboard",
    "interval.same_endpoints", "interval.fully_overlapping",
    "randomized.equal_probabilities", "randomized.duplicate_hashes",
    "stateful.repeated_state", "stateful.update_same_position",
    "implementation.duplicate_elements",
})


def has_uniform_values(taxonomy_key: str) -> bool:
    """Case này có ĐÒI HỎI các giá trị trong một tệp giống nhau không?"""
    return str(taxonomy_key or "") in UNIFORM_VALUE_CASES


def all_case_keys() -> set[str]:
    """{"geometry.collinear", "boundary.minimum", ...} — dùng để chặn case bịa."""
    return {f"{t}.{c[0]}" for t, d in THEMES.items() for c in d["cases"]}


def split_key(key: str) -> tuple[str, str]:
    theme, _, case = str(key).strip().partition(".")
    return theme, case


def default_scale(theme: str, case: str) -> str:
    """Quy mô mà trường hợp này đòi hỏi: max | min | any."""
    for code, _title, scale in THEMES.get(theme, {}).get("cases", []):
        if code == case:
            return scale
    return "any"


def case_title(theme: str, case: str) -> str:
    for code, title, _cat in THEMES.get(theme, {}).get("cases", []):
        if code == case:
            return title
    return case


def render_catalog() -> str:
    """
    Sinh phần danh mục cho prompt TỪ chính cấu trúc dữ liệu trên.

    Viết tay danh mục trong file prompt sẽ khiến hai bên trôi lệch theo thời gian,
    rồi LLM trả về case mà Python không nhận ra và bị loại im lặng.
    """
    lines = []
    for theme, data in THEMES.items():
        flag = "   [LUÔN ÁP DỤNG]" if theme in ALWAYS_APPLICABLE else ""
        lines.append(f"\n### {theme} — {data['title']}{flag}")
        lines.append(f"    Áp dụng khi: {data['when']}")
        for code, title, scale in data["cases"]:
            lines.append(f"      {theme}.{code:26} {title:44} (quy mô: {scale})")
    return "\n".join(lines)


def stats() -> dict:
    per_theme = {t: len(d["cases"]) for t, d in THEMES.items()}
    return {
        "themes": len(THEMES),
        "cases_total": sum(per_theme.values()),
        "always_applicable": list(ALWAYS_APPLICABLE),
        "cases_always_considered": sum(per_theme[t] for t in ALWAYS_APPLICABLE),
        "per_theme": per_theme,
    }
